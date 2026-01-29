import torch
import torch.nn.functional as F


def logistic_logpdf(*, x, mean, logscale):
    """Elementwise log density of logistic distribution."""
    z = (x - mean) * torch.exp(-logscale)
    return z - logscale - 2.0 * F.softplus(z)


def logistic_logcdf(*, x, mean, logscale):
    """Elementwise log CDF of logistic distribution."""
    z = (x - mean) * torch.exp(-logscale)
    return F.logsigmoid(z)


def mixlogistic_logpdf(*, x, prior_logits, means, logscales):
    """Log-PDF of a mixture of logistics."""
    if x.dim() + 1 != prior_logits.dim():
        raise ValueError("x should have one fewer dimension than logits/means/logscales")
    log_probs = torch.log_softmax(prior_logits, dim=-1)
    return torch.logsumexp(
        log_probs + logistic_logpdf(x=x.unsqueeze(-1), mean=means, logscale=logscales),
        dim=-1,
    )


def mixlogistic_logcdf(*, x, prior_logits, means, logscales):
    """Log-CDF of a mixture of logistics."""
    if x.dim() + 1 != prior_logits.dim():
        raise ValueError("x should have one fewer dimension than logits/means/logscales")
    log_probs = torch.log_softmax(prior_logits, dim=-1)
    return torch.logsumexp(
        log_probs + logistic_logcdf(x=x.unsqueeze(-1), mean=means, logscale=logscales),
        dim=-1,
    )


def mixlogistic_invcdf(
    *,
    y,
    prior_logits,
    means,
    logscales,
    tol=1e-12,
    max_bisection_iters=200,
    init_bounds_scale=200.0,
):
    """Inverse CDF of a mixture of logistics using bisection."""
    if y.dim() + 1 != prior_logits.dim():
        raise ValueError("y should have one fewer dimension than logits/means/logscales")
    y = y.clamp(0.0, 1.0)

    maxscales = torch.exp(logscales).sum(dim=-1, keepdim=True)
    init_lb = (means - init_bounds_scale * maxscales).min(dim=-1).values
    init_ub = (means + init_bounds_scale * maxscales).max(dim=-1).values

    x = torch.zeros_like(y)
    lb = init_lb
    ub = init_ub

    for _ in range(max_bisection_iters):
        cur_y = torch.exp(mixlogistic_logcdf(x=x, prior_logits=prior_logits, means=means, logscales=logscales))
        gt = (cur_y > y).to(y.dtype)
        lt = 1.0 - gt
        new_x = gt * (x + lb) / 2.0 + lt * (x + ub) / 2.0
        new_lb = gt * lb + lt * x
        new_ub = gt * x + lt * ub
        diff = (new_x - x).abs().max()
        x, lb, ub = new_x, new_lb, new_ub
        if diff <= tol:
            break

    return x
