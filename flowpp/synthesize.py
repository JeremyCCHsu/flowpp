"""
Generate a tiled grid of samples from a CIFAR10 Flow++ checkpoint.
"""

import argparse
import os

import torch

from .flow_training import EMA, FlowModel
from .run_cifar import construct as cifar_construct
from .utils import seed_all, tile_imgs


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


def _latent_shape(model, *, channels, img_size, device):
    # Flow changes shape (e.g., SpaceToDepth), so infer the latent shape from a dummy input.
    dummy = torch.zeros(1, channels, img_size, img_size, device=device)
    with torch.no_grad():
        y, _ = model.flow.forward(dummy, init=False, dropout_p=0.0, verbose=False)
    return y.shape[1:]


def main():
    parser = argparse.ArgumentParser(description="Sample a 10x10 grid from a Flow++ checkpoint.")
    parser.add_argument("checkpoint", help="Path to a model_*.pt checkpoint.")
    parser.add_argument("-o", "--out", default="samples_10x10.jpg", help="Output image filename.")
    parser.add_argument("--n", type=int, default=10, help="Grid side length (default: 10 for 10x10).")
    parser.add_argument("--img-size", type=int, default=32, help="Image size (default: 32).")
    parser.add_argument("--channels", type=int, default=3, help="Image channels (default: 3).")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default=None, help="cuda, cpu, or leave empty for auto.")
    parser.add_argument("--no-ema", action="store_true", help="Do not apply EMA weights, if present.")
    args = parser.parse_args()

    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    seed_all(args.seed)
    model = _build_model(device=device)
    _materialize_params(model, channels=args.channels, img_size=args.img_size, device=device)

    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint["model"])
    if not args.no_ema and "ema" in checkpoint:
        ema = EMA(decay=0.0)
        ema.shadow = checkpoint["ema"]
        ema.apply_to(model)

    with torch.inference_mode():
        latent_shape = _latent_shape(
            model,
            channels=args.channels,
            img_size=args.img_size,
            device=device,
        )
        samples = model.sample(
            (args.n * args.n, *latent_shape),
            device=device,
        )
        samples = samples.clamp(0, 255).byte().cpu().numpy()
        tiled = tile_imgs(samples)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    from PIL import Image
    Image.fromarray(tiled).save(args.out)


if __name__ == "__main__":
    main()
