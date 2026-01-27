"""
Compute bits-per-dimension (BPD) on the CIFAR10 test set for a Flow++ checkpoint.
"""

import argparse
import math

from tqdm import tqdm
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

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
    # Run a dummy forward to initialize lazy Conv2dDDI weights before loading a checkpoint.
    dummy = torch.zeros(1, channels, img_size, img_size, device=device)
    with torch.no_grad():
        model(dummy, init=True, dropout_p=0.0)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description="Evaluate CIFAR10 BPD for a Flow++ checkpoint.")
    parser.add_argument("checkpoint", help="Path to a model_*.pt checkpoint.")
    parser.add_argument("--data-root", default="./data", help="CIFAR10 root.")
    parser.add_argument("-bz", "--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default=None, help="cuda, cpu, or leave empty for auto.")
    parser.add_argument("--no-ema", action="store_true", help="Do not apply EMA weights, if present.")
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

    transform = transforms.ToTensor()
    test_set = datasets.CIFAR10(root=args.data_root, train=False, download=True, transform=transform)
    test_loader = DataLoader(
        test_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        drop_last=False,
    )

    img_shp = next(iter(test_loader))[0].shape[1:]
    bpd_scale_factor = 1.0 / (math.log(2) * math.prod(img_shp))

    total_loss = 0.0
    total_count = 0
    model.eval()
    for batch, _ in tqdm(test_loader):
        batch = batch.to(device) * 255.0
        _, _, loss, _ = model(batch, init=False, dropout_p=0.0)
        total_loss += loss.item() * batch.shape[0]
        total_count += batch.shape[0]

    bpd = bpd_scale_factor * (total_loss / total_count)
    print(f"BPD: {bpd:.6f} (n={total_count})")


if __name__ == "__main__":
    main()
