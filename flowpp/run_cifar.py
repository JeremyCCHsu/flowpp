"""
CIFAR10 Flow++ training (PyTorch).
"""

import argparse
import math

import torch

from .flow_training import train, evaluate
from .flows import (
    CheckerboardSplit,
    ChannelSplit,
    Compose,
    ImgProc,
    Inverse,
    MixLogisticAttnCoupling,
    Norm,
    Pointwise,
    Sigmoid,
    SpaceToDepth,
    TupleFlip,
    Flow,
    GatedConv,
)


class Dequant(Flow):
    def __init__(self, *, dequant_filters, components):
        super().__init__()
        self.context_proj = torch.nn.ModuleList([
            GatedConv(32, use_nin=False) for _ in range(3)
        ])
        self.context_in = None
        self.dequant_flow = Compose([
            CheckerboardSplit(),
            Norm(), Pointwise(), MixLogisticAttnCoupling(filters=dequant_filters, blocks=2, components=components),
            TupleFlip(),
            Norm(), Pointwise(), MixLogisticAttnCoupling(filters=dequant_filters, blocks=2, components=components),
            TupleFlip(),
            Norm(), Pointwise(), MixLogisticAttnCoupling(filters=dequant_filters, blocks=2, components=components),
            TupleFlip(),
            Norm(), Pointwise(), MixLogisticAttnCoupling(filters=dequant_filters, blocks=2, components=components),
            TupleFlip(),
            Inverse(CheckerboardSplit()),
            Sigmoid(),
        ])

    def _context_proc(self, x, *, init, dropout_p):
        if self.context_in is None:
            from .flows import Conv2dDDI
            self.context_in = Conv2dDDI(32, kernel_size=3, padding=1)
        x = x / 256.0 - 0.5
        (this, that), _ = CheckerboardSplit().forward(x)
        x = torch.cat([this, that], dim=1)
        x = self.context_in(x, init=init)
        for block in self.context_proj:
            x = block(x, a=None, dropout_p=dropout_p, init=init)
        return x

    def forward(self, x, *, init=False, dropout_p=0.0, **kwargs):
        eps = torch.randn_like(x)
        eps_logp = -0.5 * (eps ** 2 + math.log(2 * math.pi))
        eps_logp = eps_logp.view(eps.shape[0], -1).sum(dim=1)
        context = self._context_proc(x, init=init, dropout_p=dropout_p)
        xd, logd = self.dequant_flow.forward(
            eps, context=context, init=init, dropout_p=dropout_p, verbose=False
        )
        return x + xd, logd - eps_logp

    def inverse(self, y, **kwargs):
        raise NotImplementedError("Dequant flow is only used in forward mode")


def construct(*, filters, dequant_filters, components, blocks):
    dequant_flow = Dequant(dequant_filters=dequant_filters, components=components)
    coupling_kwargs = dict(filters=filters, blocks=blocks, components=components)

    flow = Compose([
        ImgProc(),

        CheckerboardSplit(),
        Norm(), Pointwise(), MixLogisticAttnCoupling(**coupling_kwargs), TupleFlip(),
        Norm(), Pointwise(), MixLogisticAttnCoupling(**coupling_kwargs), TupleFlip(),
        Norm(), Pointwise(), MixLogisticAttnCoupling(**coupling_kwargs), TupleFlip(),
        Norm(), Pointwise(), MixLogisticAttnCoupling(**coupling_kwargs), TupleFlip(),
        Inverse(CheckerboardSplit()),

        SpaceToDepth(),

        ChannelSplit(),
        Norm(), Pointwise(), MixLogisticAttnCoupling(**coupling_kwargs), TupleFlip(),
        Norm(), Pointwise(), MixLogisticAttnCoupling(**coupling_kwargs), TupleFlip(),
        Inverse(ChannelSplit()),

        CheckerboardSplit(),
        Norm(), Pointwise(), MixLogisticAttnCoupling(**coupling_kwargs), TupleFlip(),
        Norm(), Pointwise(), MixLogisticAttnCoupling(**coupling_kwargs), TupleFlip(),
        Norm(), Pointwise(), MixLogisticAttnCoupling(**coupling_kwargs), TupleFlip(),
        Inverse(CheckerboardSplit()),
    ])
    return dequant_flow, flow


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval_checkpoint", type=str, default=None)
    parser.add_argument("--save_samples", type=str, default=None)
    parser.add_argument("--logdir", type=str, default="./logs/cifar10")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--val_batch_size", type=int, default=16)
    parser.add_argument("--init_batch_size", type=int, default=32)
    parser.add_argument("--eval_every", type=int, default=1)
    parser.add_argument("--data_root", type=str, default="./data")
    args = parser.parse_args()

    max_lr = 3e-4
    warmup_steps = 2000
    lr_decay = 1.0

    def lr_schedule(step):
        if step < warmup_steps:
            return max_lr * step / warmup_steps
        return max_lr * (lr_decay ** (step - warmup_steps))

    dropout_p = 0.2
    components = 32
    blocks = 10
    filters = dequant_filters = 96
    ema_decay = 0.999

    def flow_constructor():
        return construct(filters=filters, dequant_filters=dequant_filters, components=components, blocks=blocks)

    if args.eval_checkpoint:
        evaluate(
            flow_constructor=flow_constructor,
            seed=0,
            restore_checkpoint=args.eval_checkpoint,
            samples_filename=args.save_samples,
            batch_size=args.batch_size,
            dataset_root=args.data_root,
        )
        return

    train(
        flow_constructor=flow_constructor,
        logdir=args.logdir,
        lr_schedule=lr_schedule,
        dropout_p=dropout_p,
        seed=0,
        init_bs=args.init_batch_size,
        total_bs=args.batch_size,
        val_bs=args.val_batch_size,
        ema_decay=ema_decay,
        steps_per_log=100,
        epochs_per_val=args.eval_every,
        max_grad_norm=1.0,
        dataset_root=args.data_root,
    )


if __name__ == "__main__":
    main()
