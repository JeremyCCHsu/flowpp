"""
Compute FID between CIFAR10 test set and samples from a Flow++ checkpoint.
"""

import argparse
import math

from tqdm import tqdm
import torch
import torch.nn.functional as F
from torchvision import datasets, transforms
from torchvision.models import inception_v3, Inception_V3_Weights

from .flow_training import EMA, FlowModel
from .run_cifar import construct as cifar_construct
from .utils import seed_all


def _build_model(*, device):
    components = 32
    blocks = 10
    filters = 96
    dequant_filters = 96
    dequant_flow, flow = cifar_construct(
        filters=filters,
        dequant_filters=dequant_filters,
        components=components,
        blocks=blocks,
    )
    return FlowModel(dequant_flow, flow).to(device)


def _materialize_params(model, *, channels, img_size, device):
    dummy = torch.zeros(1, channels, img_size, img_size, device=device)
    with torch.no_grad():
        model(dummy, init=True, dropout_p=0.0)


def _latent_shape(model, *, channels, img_size, device):
    dummy = torch.zeros(1, channels, img_size, img_size, device=device)
    with torch.no_grad():
        y, _ = model.flow.forward(dummy, init=False, dropout_p=0.0, verbose=False)
    return y.shape[1:]


def _get_inception(device):
    weights = Inception_V3_Weights.IMAGENET1K_V1
    model = inception_v3(weights=weights, aux_logits=True)
    model.AuxLogits = None
    model.fc = torch.nn.Identity()
    model.eval().to(device)
    # Some torchvision versions don't expose mean/std in weights.meta.
    mean_vals = weights.meta.get("mean", [0.485, 0.456, 0.406])
    std_vals = weights.meta.get("std", [0.229, 0.224, 0.225])
    mean = torch.tensor(mean_vals, device=device).view(1, 3, 1, 1)
    std = torch.tensor(std_vals, device=device).view(1, 3, 1, 1)
    return model, mean, std


@torch.inference_mode()
def _features_from_batch(model, x, *, mean, std):
    # x is float in [0, 1], shape NCHW.
    x = F.interpolate(x, size=(299, 299), mode="bilinear", align_corners=False)
    x = (x - mean) / std
    feats = model(x)
    return feats


def _compute_stats(features):
    # features: NxD float64
    mu = features.mean(dim=0)
    xc = features - mu
    cov = (xc.t() @ xc) / (features.shape[0] - 1)
    return mu, cov


def _sqrtm_psd(mat):
    # Symmetric PSD matrix square root via eigen-decomposition.
    vals, vecs = torch.linalg.eigh(mat)
    vals = torch.clamp(vals, min=0.0)
    sqrt_vals = torch.sqrt(vals)
    return (vecs * sqrt_vals.unsqueeze(0)) @ vecs.t()


def _fid(mu1, cov1, mu2, cov2):
    diff = mu1 - mu2
    cov1 = (cov1 + cov1.t()) * 0.5
    cov2 = (cov2 + cov2.t()) * 0.5
    cov1_sqrt = _sqrtm_psd(cov1)
    prod = cov1_sqrt @ cov2 @ cov1_sqrt
    prod = (prod + prod.t()) * 0.5
    covmean = _sqrtm_psd(prod)
    return diff.dot(diff) + torch.trace(cov1 + cov2 - 2.0 * covmean)


def main():
    parser = argparse.ArgumentParser(description="FID on CIFAR10 test set vs model samples.")
    parser.add_argument("checkpoint", help="Path to a model_*.pt checkpoint.")
    parser.add_argument("--data-root", default="./data", help="CIFAR10 root.")
    parser.add_argument("-bz", "--batch_size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default=None, help="cuda, cpu, or leave empty for auto.")
    parser.add_argument("--no-ema", action="store_true", help="Do not apply EMA weights, if present.")
    parser.add_argument("--n", type=int, default=None, help="Number of samples (default: size of test set).")
    args = parser.parse_args()

    device = torch.device(args.device) if args.device else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    seed_all(args.seed)

    model = _build_model(device=device)
    _materialize_params(model, channels=3, img_size=32, device=device)

    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint["model"])
    if not args.no_ema and "ema" in checkpoint:
        ema = EMA(decay=0.0)
        ema.shadow = checkpoint["ema"]
        ema.apply_to(model)

    inception, mean, std = _get_inception(device)

    transform = transforms.ToTensor()
    test_set = datasets.CIFAR10(root=args.data_root, train=False, download=True, transform=transform)
    total = len(test_set) if args.n is None else args.n
    real_loader = torch.utils.data.DataLoader(
        test_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        drop_last=False,
    )

    real_feats = []
    gen_feats = []
    latent_shape = _latent_shape(model, channels=3, img_size=32, device=device)
    seen = 0
    for batch, _ in tqdm(real_loader):
        if seen >= total:
            break
        batch = batch[: total - seen].to(device)
        feats = _features_from_batch(inception, batch, mean=mean, std=std)
        real_feats.append(feats.cpu())
        seen += batch.shape[0]

        samples = model.sample((batch.shape[0], *latent_shape), device=device)
        samples = samples.clamp(0, 255).float().div(255.0)
        feats = _features_from_batch(inception, samples, mean=mean, std=std)
        gen_feats.append(feats.cpu())

    # remaining = total
    # while remaining > 0:
    #     bs = min(args.batch_size, remaining)
    #     remaining -= bs

    real_feats = torch.cat(real_feats, dim=0).double()
    gen_feats = torch.cat(gen_feats, dim=0).double()
    mu_r, cov_r = _compute_stats(real_feats)
    mu_g, cov_g = _compute_stats(gen_feats)
    fid_val = _fid(mu_r, cov_r, mu_g, cov_g)
    print(f"FID: {fid_val.item():.6f} (n={total})")


if __name__ == "__main__":
    main()
