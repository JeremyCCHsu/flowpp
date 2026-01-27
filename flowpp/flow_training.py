import math
import os
from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from .flows import sumflat
from .utils import TensorBoardOutput, seed_all, tile_imgs


@dataclass
class EMA:
    decay: float
    shadow: dict | None = None
    backup: dict | None = None

    def init(self, model):
        self.shadow = {name: p.detach().clone() for name, p in model.named_parameters() if p.requires_grad}

    def update(self, model):
        if self.shadow is None:
            self.init(model)
        for name, p in model.named_parameters():
            if name in self.shadow:
                self.shadow[name].mul_(self.decay).add_(p.detach(), alpha=1 - self.decay)

    def apply_to(self, model):
        if self.shadow is None:
            return
        self.backup = {}
        for name, p in model.named_parameters():
            if name in self.shadow:
                self.backup[name] = p.detach().clone()
                p.data.copy_(self.shadow[name])

    def restore(self, model):
        if not self.backup:
            return
        for name, p in model.named_parameters():
            if name in self.backup:
                p.data.copy_(self.backup[name])
        self.backup = None


class FlowModel(torch.nn.Module):
    def __init__(self, dequant_flow, flow):
        super().__init__()
        self.dequant_flow = dequant_flow
        self.flow = flow

    def forward(self, x, *, init=False, dropout_p=0.0):
        dequant_x, dequant_logd = self.dequant_flow.forward(x, init=init, dropout_p=dropout_p)
        y, main_logd = self.flow.forward(dequant_x, init=init, dropout_p=dropout_p)
        logp = -0.5 * (y ** 2 + math.log(2 * math.pi))
        logp = sumflat(logp)
        total_logp = dequant_logd + main_logd + logp
        loss = -total_logp.mean()
        return dequant_x, y, loss, total_logp

    @torch.no_grad()
    def sample(self, shape, *, device):
        z = torch.randn(*shape, device=device)
        x, _ = self.flow.inverse(z, init=False, dropout_p=0.0)
        return x


def load_cifar10(*, data_root, batch_size, num_workers=4):
    transform = transforms.ToTensor()
    train_set = datasets.CIFAR10(root=data_root, train=True, download=True, transform=transform)
    val_set = datasets.CIFAR10(root=data_root, train=False, download=True, transform=transform)

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers, drop_last=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=num_workers, drop_last=False)
    return train_loader, val_loader


@torch.no_grad()
def _run_validation(model, val_loader, bpd_scale_factor, device, logger, step, sample_every=None):
    model.eval()
    total_loss = 0.0
    total_count = 0
    for batch, _ in val_loader:
        batch = batch.to(device) * 255.0
        _, _, loss, _ = model(batch, init=False, dropout_p=0.0)
        total_loss += loss.item() * batch.shape[0]
        total_count += batch.shape[0]
    val_loss = total_loss / total_count
    if logger is not None:
        logger.writekvs([("val_bpd", bpd_scale_factor * val_loss), ("num_val_examples", total_count)], step)
    model.train()


def train(
    *,
    flow_constructor,
    logdir,
    lr_schedule,
    dropout_p,
    seed,
    init_bs,
    total_bs,
    ema_decay,
    steps_per_log,
    epochs_per_val,
    max_grad_norm,
    dataset_root="./data",
    device=None,
):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    seed_all(seed)

    train_loader, val_loader = load_cifar10(data_root=dataset_root, batch_size=total_bs)
    img_shp = next(iter(train_loader))[0].shape[1:]
    bpd_scale_factor = 1.0 / (math.log(2) * np.prod(img_shp))

    dequant_flow, flow = flow_constructor()
    model = FlowModel(dequant_flow, flow).to(device)
    ema = EMA(ema_decay)

    os.makedirs(logdir, exist_ok=True)
    checkpointdir = os.path.join(logdir, "checkpoints")
    os.makedirs(checkpointdir, exist_ok=True)
    logger = TensorBoardOutput(logdir)

    # Data-dependent init
    init_batch = next(iter(train_loader))[0][:init_bs].to(device) * 255.0
    model.train()
    model(init_batch, init=True, dropout_p=dropout_p)
    ema.init(model)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr_schedule(0))

    step = 0
    for epoch in range(999999):
        if epoch % epochs_per_val == 0:
            ema.apply_to(model)
            _run_validation(model, val_loader, bpd_scale_factor, device, logger, step)
            ema.restore(model)
            torch.save(
                {
                    "model": model.state_dict(),
                    "ema": ema.shadow,
                    "optimizer": optimizer.state_dict(),
                    "step": step,
                    "epoch": epoch,
                },
                os.path.join(checkpointdir, f"model_{step}.pt"),
            )

        for batch, _ in train_loader:
            batch = batch.to(device) * 255.0
            lr = lr_schedule(step)
            for param_group in optimizer.param_groups:
                param_group["lr"] = lr

            optimizer.zero_grad(set_to_none=True)
            _, _, loss, _ = model(batch, init=False, dropout_p=dropout_p)
            loss.backward()
            if max_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()
            ema.update(model)

            if step % steps_per_log == 0:
                logger.writekvs(
                    [
                        ("iter", step),
                        ("epoch", epoch),
                        ("bpd", bpd_scale_factor * loss.item()),
                        ("lr", lr),
                    ],
                    step,
                )
            step += 1


def evaluate(*, flow_constructor, seed, restore_checkpoint, batch_size=64, dataset_root="./data", device=None,
             samples_filename=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    seed_all(seed)
    _, val_loader = load_cifar10(data_root=dataset_root, batch_size=batch_size)
    img_shp = next(iter(val_loader))[0].shape[1:]
    bpd_scale_factor = 1.0 / (math.log(2) * np.prod(img_shp))

    dequant_flow, flow = flow_constructor()
    model = FlowModel(dequant_flow, flow).to(device)
    checkpoint = torch.load(restore_checkpoint, map_location=device)
    model.load_state_dict(checkpoint["model"])
    ema = EMA(decay=0.0)
    if "ema" in checkpoint:
        ema.shadow = checkpoint["ema"]
        ema.apply_to(model)

    logger = TensorBoardOutput(os.path.dirname(restore_checkpoint)) if samples_filename else None
    _run_validation(model, val_loader, bpd_scale_factor, device, logger, step=checkpoint.get("step", 0))

    if samples_filename:
        with torch.no_grad():
            samples = model.sample((64, *img_shp), device=device)
            samples = samples.clamp(0, 255).byte().cpu().numpy()
            tiled = tile_imgs(samples)
            from PIL import Image
            Image.fromarray(tiled).save(samples_filename)
