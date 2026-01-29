import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from .logistic import mixlogistic_logcdf, mixlogistic_logpdf, mixlogistic_invcdf


@dataclass
class VarConfig:
    init: bool = False


def sumflat(x):
    return x.view(x.shape[0], -1).sum(dim=1)


def gaussian_sample_logp(shape, *, device=None, dtype=None):
    eps = torch.randn(*shape, device=device, dtype=dtype)
    logp = -0.5 * (eps ** 2 + math.log(2 * math.pi))
    return eps, sumflat(logp)


def inverse_sigmoid(x):
    return torch.log(x) - torch.log1p(-x)


class Flow(nn.Module):
    def forward(self, x, *, init=False, dropout_p=0.0, context=None, verbose=True):
        raise NotImplementedError

    def inverse(self, y, *, init=False, dropout_p=0.0, context=None, verbose=True):
        raise NotImplementedError


class Inverse(Flow):
    def __init__(self, base_flow):
        super().__init__()
        self.base_flow = base_flow

    def forward(self, x, **kwargs):
        return self.base_flow.inverse(x, **kwargs)

    def inverse(self, y, **kwargs):
        return self.base_flow.forward(y, **kwargs)


class Compose(Flow):
    def __init__(self, flows):
        super().__init__()
        self.flows = nn.ModuleList(flows)

    @staticmethod
    def _maybe_tqdm(iterable, desc, verbose=False):
        return tqdm(iterable, desc=desc) if verbose else iterable

    def forward(self, x, **kwargs):
        bs = (x[0] if isinstance(x, tuple) else x).shape[0]
        logd_terms = []
        for f in self._maybe_tqdm(self.flows, desc="forward", verbose=kwargs.get("verbose", True)):
            x, l = f.forward(x, **kwargs)
            if l is not None:
                logd_terms.append(l)
        base = x[0] if isinstance(x, tuple) else x
        return x, torch.stack(logd_terms, dim=0).sum(dim=0) if logd_terms else base.new_zeros(bs)

    def inverse(self, y, **kwargs):
        bs = (y[0] if isinstance(y, tuple) else y).shape[0]
        logd_terms = []
        for f in self._maybe_tqdm(self.flows[::-1], desc="inverse", verbose=kwargs.get("verbose", True)):
            y, l = f.inverse(y, **kwargs)
            if l is not None:
                logd_terms.append(l)
        base = y[0] if isinstance(y, tuple) else y
        return y, torch.stack(logd_terms, dim=0).sum(dim=0) if logd_terms else base.new_zeros(bs)


class Sigmoid(Flow):
    def forward(self, x, **kwargs):
        y = torch.sigmoid(x)
        logd = -F.softplus(x) - F.softplus(-x)
        return y, sumflat(logd)

    def inverse(self, y, **kwargs):
        eps = 1e-6
        y = y.clamp(eps, 1 - eps)
        x = inverse_sigmoid(y)
        logd = -torch.log(y) - torch.log1p(-y)
        return x, sumflat(logd)


class ImgProc(Flow):
    def __init__(self, max_val=256.0):
        super().__init__()
        self.max_val = max_val
        self._sigmoid = Sigmoid()

    def forward(self, x, **kwargs):
        x = x * (0.9 / self.max_val) + 0.05
        x, logd = self._sigmoid.inverse(x)
        logd = logd + math.log(0.9 / self.max_val) * x[0].numel()
        return x, logd

    def inverse(self, y, **kwargs):
        y, logd = self._sigmoid.forward(y)
        y = (y - 0.05) / (0.9 / self.max_val)
        logd = logd - math.log(0.9 / self.max_val) * y[0].numel()
        return y, logd


class TupleFlip(Flow):
    def forward(self, x, **kwargs):
        if not isinstance(x, tuple):
            raise ValueError("TupleFlip expects a tuple input")
        a, b = x
        return (b, a), None

    def inverse(self, y, **kwargs):
        if not isinstance(y, tuple):
            raise ValueError("TupleFlip expects a tuple input")
        a, b = y
        return (b, a), None


class SpaceToDepth(Flow):
    def __init__(self, block_size=2):
        super().__init__()
        self.block_size = block_size

    def forward(self, x, **kwargs):
        return F.pixel_unshuffle(x, self.block_size), None

    def inverse(self, y, **kwargs):
        return F.pixel_shuffle(y, self.block_size), None


class CheckerboardSplit(Flow):
    def forward(self, x, **kwargs):
        if x.dim() != 4:
            raise ValueError("CheckerboardSplit expects NCHW tensors")
        b, c, h, w = x.shape
        if w % 2 != 0:
            raise ValueError("Width must be divisible by 2")
        x = x.reshape(b, c, h, w // 2, 2)
        a = x[..., 0]
        b_tensor = x[..., 1]
        return (a, b_tensor), None

    def inverse(self, y, **kwargs):
        if not isinstance(y, tuple):
            raise ValueError("CheckerboardSplit expects a tuple input")
        a, b = y
        if a.shape != b.shape:
            raise ValueError("CheckerboardSplit inputs must match")
        bsz, c, h, w_half = a.shape
        x = torch.stack([a, b], dim=-1)
        x = x.reshape(bsz, c, h, w_half * 2)
        return x, None


class ChannelSplit(Flow):
    def forward(self, x, **kwargs):
        if x.dim() != 4 or x.shape[1] % 2 != 0:
            raise ValueError("ChannelSplit expects NCHW with even channels")
        return torch.chunk(x, 2, dim=1), None

    def inverse(self, y, **kwargs):
        if not isinstance(y, tuple):
            raise ValueError("ChannelSplit expects a tuple input")
        a, b = y
        return torch.cat([a, b], dim=1), None


class Conv2dDDI(nn.Module):
    def __init__(self, out_channels=None, kernel_size=3, stride=1, padding=1, init_scale=1.0, in_channels=None):
        super().__init__()
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.init_scale = init_scale
        self.weight = None
        self.bias = None
        self.initialized = False
        if in_channels is not None:
            self._init_params(in_channels)

    def _init_params(self, in_channels, device, dtype):
        if self.out_channels is None:
            raise ValueError("out_channels must be set before initialization")
        weight = torch.randn(
            self.out_channels, in_channels, self.kernel_size, self.kernel_size, device=device, dtype=dtype
        ) * 0.05
        bias = torch.zeros(self.out_channels, device=device, dtype=dtype)
        self.weight = nn.Parameter(weight)
        self.bias = nn.Parameter(bias)

    def forward(self, x, *, init=False):
        if self.weight is None:
            self._init_params(x.shape[1], x.device, x.dtype)
        if init and not self.initialized:
            with torch.no_grad():
                y = F.conv2d(x, self.weight, self.bias, stride=self.stride, padding=self.padding)
                m = y.mean(dim=(0, 2, 3))
                v = y.var(dim=(0, 2, 3), unbiased=False)
                scale = self.init_scale * torch.rsqrt(v + 1e-8)
                self.weight.mul_(scale[:, None, None, None])
                self.bias.sub_(m * scale)
            self.initialized = True
        return F.conv2d(x, self.weight, self.bias, stride=self.stride, padding=self.padding)


class LayerNorm2d(nn.Module):
    def __init__(self, channels, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.g = nn.Parameter(torch.ones(1, channels, 1, 1))
        self.b = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, x):
        u = x.mean(dim=1, keepdim=True)
        s = (x - u).pow(2).mean(dim=1, keepdim=True)
        return (x - u) * torch.rsqrt(s + self.eps) * self.g + self.b


class ConcatELU(nn.Module):
    def forward(self, x):
        return F.elu(torch.cat([x, -x], dim=1))


def gate(x):
    a, b = torch.chunk(x, 2, dim=1)
    return a * torch.sigmoid(b)


class GatedConv(nn.Module):
    def __init__(self, num_filters, use_nin, init_scale=0.1):
        super().__init__()
        self.nonlinearity = ConcatELU()
        self.conv1 = Conv2dDDI(num_filters, kernel_size=3, padding=1)
        self.aux_proj = Conv2dDDI(num_filters, kernel_size=1, padding=0)
        self.use_nin = use_nin
        self.conv2 = Conv2dDDI(num_filters * 2, kernel_size=1 if use_nin else 3, padding=0 if use_nin else 1,
                               init_scale=init_scale)

    def forward(self, x, *, a=None, dropout_p=0.0, init=False):
        c1 = self.conv1(self.nonlinearity(x), init=init)
        if a is not None:
            c1 = c1 + self.aux_proj(self.nonlinearity(a), init=init)
        c1 = self.nonlinearity(c1)
        if dropout_p > 0:
            c1 = F.dropout(c1, p=dropout_p, training=self.training)
        c2 = self.conv2(c1, init=init)
        return x + gate(c2)


class GatedAttn(nn.Module):
    def __init__(self, heads, init_scale=0.1):
        super().__init__()
        self.heads = heads
        self.nonlinearity = ConcatELU()
        self.proj1 = Conv2dDDI(out_channels=None, kernel_size=1, padding=0)
        self.proj2 = Conv2dDDI(out_channels=None, kernel_size=1, padding=0, init_scale=init_scale)

    def _ensure_proj(self, channels):
        if self.proj1.out_channels is None:
            self.proj1.out_channels = 3 * channels
        if self.proj2.out_channels is None:
            self.proj2.out_channels = 2 * channels

    def forward(self, x, *, pos_emb, dropout_p=0.0, init=False):
        b, c, h, w = x.shape
        if c % self.heads != 0:
            raise ValueError("channels must be divisible by heads")
        self._ensure_proj(c)
        c_input = x + pos_emb
        c_proj = self.proj1(c_input, init=init)
        dim = c // self.heads
        t = h * w
        c_proj = c_proj.reshape(b, 3, self.heads, dim, t).permute(1, 0, 2, 4, 3)
        q, k, v = c_proj[0], c_proj[1], c_proj[2]
        w_attn = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(dim)
        w_attn = torch.softmax(w_attn, dim=-1)
        a = torch.matmul(w_attn, v)
        a = a.permute(0, 2, 1, 3).contiguous().reshape(b, t, c)
        a = a.reshape(b, h, w, c).permute(0, 3, 1, 2)
        if dropout_p > 0:
            a = F.dropout(a, p=dropout_p, training=self.training)
        c2 = self.proj2(a, init=init)
        return x + gate(c2)


class Norm(Flow):
    class _Params(nn.Module):
        def __init__(self, shape, device, dtype):
            super().__init__()
            self.g = nn.Parameter(torch.ones(shape, device=device, dtype=dtype))
            self.b = nn.Parameter(torch.zeros(shape, device=device, dtype=dtype))
            self.initialized = False

    def __init__(self, init_scale=1.0):
        super().__init__()
        self.init_scale = init_scale
        self.params = nn.ModuleList()

    def _get_params(self, idx, shape, device, dtype):
        while idx >= len(self.params):
            self.params.append(self._Params(shape, device, dtype))
        p = self.params[idx]
        if p.g.shape != shape:
            raise ValueError("Norm parameter shape mismatch")
        return p

    def _apply_norm(self, x, p, forward, init):
        if init and not p.initialized:
            with torch.no_grad():
                m = x.mean(dim=0)
                v = x.var(dim=0, unbiased=False)
                g = self.init_scale * torch.rsqrt(v + 1e-8)
                b = -m * g
                p.g.copy_(g)
                p.b.copy_(b)
            p.initialized = True
        g = torch.clamp(p.g, min=1e-10)
        logd = torch.sum(torch.log(g))
        if forward:
            out = x * g.unsqueeze(0) + p.b.unsqueeze(0)
        else:
            out = (x - p.b.unsqueeze(0)) / g.unsqueeze(0)
            logd = -logd
        return out, logd

    def forward(self, x, *, init=False, **kwargs):
        if isinstance(x, tuple):
            outs = []
            logd_total = x[0].new_zeros(())
            for i, xi in enumerate(x):
                p = self._get_params(i, xi.shape[1:], xi.device, xi.dtype)
                out, logd = self._apply_norm(xi, p, True, init)
                outs.append(out)
                logd_total = logd_total + logd
            logd = logd_total.expand(x[0].shape[0])
            return tuple(outs), logd
        p = self._get_params(0, x.shape[1:], x.device, x.dtype)
        out, logd = self._apply_norm(x, p, True, init)
        logd = torch.full((x.shape[0],), logd, device=x.device, dtype=x.dtype)
        return out, logd

    def inverse(self, y, *, init=False, **kwargs):
        if isinstance(y, tuple):
            outs = []
            logd_total = y[0].new_zeros(())
            for i, yi in enumerate(y):
                p = self._get_params(i, yi.shape[1:], yi.device, yi.dtype)
                out, logd = self._apply_norm(yi, p, False, init)
                outs.append(out)
                logd_total = logd_total + logd
            logd = logd_total.expand(y[0].shape[0])
            return tuple(outs), logd
        p = self._get_params(0, y.shape[1:], y.device, y.dtype)
        out, logd = self._apply_norm(y, p, False, init)
        logd = torch.full((y.shape[0],), logd, device=y.device, dtype=y.dtype)
        return out, logd


class Pointwise(Flow):
    class _Params(nn.Module):
        def __init__(self, channels, noisy_identity_init, device, dtype):
            super().__init__()
            if noisy_identity_init:
                w = torch.eye(channels, device=device, dtype=dtype) + noisy_identity_init * torch.randn(
                    channels, channels, device=device, dtype=dtype
                )
            else:
                w, _ = torch.linalg.qr(torch.randn(channels, channels, device=device, dtype=dtype))
            self.weight = nn.Parameter(w)

    def __init__(self, noisy_identity_init=0.001):
        super().__init__()
        self.noisy_identity_init = noisy_identity_init
        self.params = nn.ModuleList()

    def _get_params(self, idx, channels, device, dtype):
        while idx >= len(self.params):
            self.params.append(self._Params(channels, self.noisy_identity_init, device, dtype))
        return self.params[idx]

    @staticmethod
    def _nin(x, w):
        b, c, h, w_sp = x.shape
        x_flat = x.permute(0, 2, 3, 1).contiguous().view(-1, c)
        y = x_flat @ w
        y = y.view(b, h, w_sp, -1).permute(0, 3, 1, 2)
        return y

    def _logdet(self, w, h, w_sp, forward, device, dtype):
        sign, logabsdet = torch.linalg.slogdet(w.double())
        logd = (h * w_sp) * logabsdet.to(dtype)
        if not forward:
            logd = -logd
        return logd.reshape(1)

    def forward(self, x, *, init=False, **kwargs):
        if isinstance(x, tuple):
            outs = []
            logd_total = x[0].new_zeros(())
            for i, xi in enumerate(x):
                p = self._get_params(i, xi.shape[1], xi.device, xi.dtype)
                out = self._nin(xi, p.weight)
                logd_total = logd_total + self._logdet(p.weight, xi.shape[2], xi.shape[3], True, xi.device, xi.dtype)
                outs.append(out)
            logd = logd_total.expand(x[0].shape[0])
            return tuple(outs), logd
        p = self._get_params(0, x.shape[1], x.device, x.dtype)
        out = self._nin(x, p.weight)
        logd = self._logdet(p.weight, x.shape[2], x.shape[3], True, x.device, x.dtype).expand(x.shape[0])
        return out, logd

    def inverse(self, y, *, init=False, **kwargs):
        if isinstance(y, tuple):
            outs = []
            logd_total = y[0].new_zeros(())
            for i, yi in enumerate(y):
                p = self._get_params(i, yi.shape[1], yi.device, yi.dtype)
                w_inv = torch.inverse(p.weight)
                out = self._nin(yi, w_inv)
                logd_total = logd_total + self._logdet(p.weight, yi.shape[2], yi.shape[3], False, yi.device, yi.dtype)
                outs.append(out)
            logd = logd_total.expand(y[0].shape[0])
            return tuple(outs), logd
        p = self._get_params(0, y.shape[1], y.device, y.dtype)
        w_inv = torch.inverse(p.weight)
        out = self._nin(y, w_inv)
        logd = self._logdet(p.weight, y.shape[2], y.shape[3], False, y.device, y.dtype).expand(y.shape[0])
        return out, logd


class ElemwiseAffine(Flow):
    def __init__(self, *, scales, biases, logscales=None):
        super().__init__()
        self.scales = scales
        self.biases = biases
        self.logscales = logscales

    def _get_logscales(self):
        return torch.log(self.scales) if self.logscales is None else self.logscales

    def forward(self, x, **kwargs):
        logscales = self._get_logscales()
        return (x * self.scales + self.biases), sumflat(logscales)

    def inverse(self, y, **kwargs):
        logscales = self._get_logscales()
        return ((y - self.biases) / self.scales), sumflat(-logscales)


class MixLogisticCDF(Flow):
    def __init__(self, *, logits, means, logscales, min_logscale=-7.0):
        super().__init__()
        self.logits = logits
        self.means = means
        self.logscales = logscales
        self.min_logscale = min_logscale

    def _get_logistic_kwargs(self):
        return dict(
            prior_logits=self.logits,
            means=self.means,
            logscales=torch.clamp(self.logscales, min=self.min_logscale),
        )

    def forward(self, x, **kwargs):
        logistic_kwargs = self._get_logistic_kwargs()
        out = torch.exp(mixlogistic_logcdf(x=x, **logistic_kwargs))
        logd = mixlogistic_logpdf(x=x, **logistic_kwargs)
        return out, sumflat(logd)

    def inverse(self, y, **kwargs):
        logistic_kwargs = self._get_logistic_kwargs()
        out = mixlogistic_invcdf(y=y.clamp(0.0, 1.0), **logistic_kwargs)
        logd = -mixlogistic_logpdf(x=out, **logistic_kwargs)
        return out, sumflat(logd)


class MixLogisticAttnCoupling(Flow):
    def __init__(self, filters, blocks, components, heads=4, init_scale=0.1, min_logscale=-7.0):
        super().__init__()
        self.filters = filters
        self.blocks = blocks
        self.components = components
        self.heads = heads
        self.init_scale = init_scale
        self.min_logscale = min_logscale
        self.pos_emb = None
        self.proj_in = Conv2dDDI(filters, kernel_size=3, padding=1)
        self.conv_blocks = nn.ModuleList([GatedConv(filters, use_nin=True) for _ in range(blocks)])
        self.ln1 = nn.ModuleList([LayerNorm2d(filters) for _ in range(blocks)])
        self.attn_blocks = nn.ModuleList([GatedAttn(heads=heads) for _ in range(blocks)])
        self.ln2 = nn.ModuleList([LayerNorm2d(filters) for _ in range(blocks)])
        self.proj_out = Conv2dDDI(None, kernel_size=3, padding=1, init_scale=init_scale)

    def _ensure_pos_emb(self, x):
        b, c, h, w = x.shape
        if self.pos_emb is None:
            self.pos_emb = nn.Parameter(torch.randn(1, self.filters, h, w, device=x.device, dtype=x.dtype) * 0.01)

    def _coupling_net(self, x, *, context, dropout_p, init):
        self._ensure_pos_emb(x)
        if self.proj_out.out_channels is None:
            self.proj_out.out_channels = x.shape[1] * (2 + 3 * self.components)
        x = self.proj_in(x, init=init)
        for i in range(self.blocks):
            x = self.conv_blocks[i](x, a=context, dropout_p=dropout_p, init=init)
            x = self.ln1[i](x)
            x = self.attn_blocks[i](x, pos_emb=self.pos_emb, dropout_p=dropout_p, init=init)
            x = self.ln2[i](x)
        x = self.proj_out(x, init=init)
        b, c, h, w = x.shape
        x = x.reshape(b, c // (2 + 3 * self.components), 2 + 3 * self.components, h, w)
        s = torch.tanh(x[:, :, 0])
        t = x[:, :, 1]
        rest = x[:, :, 2:]
        ml_logits, ml_means, ml_logscales = torch.chunk(rest, 3, dim=2)
        ml_logits = ml_logits.permute(0, 1, 3, 4, 2)
        ml_means = ml_means.permute(0, 1, 3, 4, 2)
        ml_logscales = ml_logscales.permute(0, 1, 3, 4, 2)
        return s, t, ml_logits, ml_means, ml_logscales

    def forward(self, x, *, init=False, dropout_p=0.0, context=None, **kwargs):
        if not isinstance(x, tuple):
            raise ValueError("MixLogisticAttnCoupling expects tuple input")
        cf, ef = x
        s, t, ml_logits, ml_means, ml_logscales = self._coupling_net(cf, context=context, dropout_p=dropout_p, init=init)
        ml_logscales = torch.clamp(ml_logscales, min=self.min_logscale)
        # MixLogisticCDF forward
        cdf_out = torch.exp(mixlogistic_logcdf(x=ef, prior_logits=ml_logits, means=ml_means, logscales=ml_logscales))
        logd1 = mixlogistic_logpdf(x=ef, prior_logits=ml_logits, means=ml_means, logscales=ml_logscales)
        # Sigmoid inverse
        eps = 1e-6
        cdf_out = cdf_out.clamp(eps, 1 - eps)
        x2 = inverse_sigmoid(cdf_out)
        logd2 = -torch.log(cdf_out) - torch.log1p(-cdf_out)
        # Affine
        y = x2 * torch.exp(s) + t
        logd3 = s
        logd = sumflat(logd1 + logd2 + logd3)
        return (cf, y), logd

    def inverse(self, y, *, init=False, dropout_p=0.0, context=None, **kwargs):
        if not isinstance(y, tuple):
            raise ValueError("MixLogisticAttnCoupling expects tuple input")
        cf, ef = y
        s, t, ml_logits, ml_means, ml_logscales = self._coupling_net(cf, context=context, dropout_p=dropout_p, init=init)
        ml_logscales = torch.clamp(ml_logscales, min=self.min_logscale)
        # Affine inverse
        x2 = (ef - t) * torch.exp(-s)
        logd3 = -s
        # Sigmoid forward
        u = torch.sigmoid(x2)
        logd2 = -F.softplus(x2) - F.softplus(-x2)
        # MixLogisticCDF inverse
        out = mixlogistic_invcdf(y=u, prior_logits=ml_logits, means=ml_means, logscales=ml_logscales)
        logd1 = -mixlogistic_logpdf(x=out, prior_logits=ml_logits, means=ml_means, logscales=ml_logscales)
        logd = sumflat(logd1 + logd2 + logd3)
        return (cf, out), logd
