import math
import os
from dataclasses import dataclass
import sys

from tqdm import tqdm
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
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
        y, main_logd = self.flow.forward(dequant_x, init=init, dropout_p=dropout_p, verbose=False)
        logp = -0.5 * (y ** 2 + math.log(2 * math.pi))
        logp = sumflat(logp)
        total_logp = dequant_logd + main_logd + logp
        loss = -total_logp.mean()
        return dequant_x, y, loss, total_logp

    @torch.no_grad()
    def sample(self, shape, *, device):
        z = torch.randn(*shape, device=device)
        x, _ = self.flow.inverse(z, init=False, dropout_p=0.0, verbose=False)
        return x


def load_cifar10(*, data_root, batch_size, val_batch_size=None, num_workers=4):
    transform = transforms.ToTensor()
    train_set = datasets.CIFAR10(root=data_root, train=True, download=True, transform=transform)
    val_set = datasets.CIFAR10(root=data_root, train=False, download=True, transform=transform)

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers, drop_last=True)
    if val_batch_size is None:
        val_batch_size = batch_size
    val_loader = DataLoader(val_set, batch_size=val_batch_size, shuffle=False, num_workers=num_workers, drop_last=False)
    return train_loader, val_loader


def _get_dist_info():
    if not dist.is_available():
        return {"distributed": False, "rank": 0, "local_rank": 0, "world_size": 1}
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size <= 1:
        return {"distributed": False, "rank": 0, "local_rank": 0, "world_size": 1}
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    return {"distributed": True, "rank": rank, "local_rank": local_rank, "world_size": world_size}


def _init_distributed():
    info = _get_dist_info()
    if not info["distributed"]:
        return info
    if dist.is_initialized():
        return info
    backend = "nccl" if torch.cuda.is_available() else "gloo"
    dist.init_process_group(backend=backend, rank=info["rank"], world_size=info["world_size"])
    return info


def _load_cifar10_distributed(*, data_root, batch_size, val_batch_size=None, num_workers=4, rank, world_size):
    transform = transforms.ToTensor()
    if rank == 0:
        train_set = datasets.CIFAR10(root=data_root, train=True, download=True, transform=transform)
        val_set = datasets.CIFAR10(root=data_root, train=False, download=True, transform=transform)
        dist.barrier()
    else:
        dist.barrier()
        train_set = datasets.CIFAR10(root=data_root, train=True, download=False, transform=transform)
        val_set = datasets.CIFAR10(root=data_root, train=False, download=False, transform=transform)

    train_sampler = DistributedSampler(train_set, num_replicas=world_size, rank=rank, shuffle=True, drop_last=True)
    val_sampler = DistributedSampler(val_set, num_replicas=world_size, rank=rank, shuffle=False, drop_last=False)

    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        sampler=train_sampler,
        shuffle=False,
        num_workers=num_workers,
        drop_last=True,
    )
    if val_batch_size is None:
        val_batch_size = batch_size
    val_loader = DataLoader(
        val_set,
        batch_size=val_batch_size,
        sampler=val_sampler,
        shuffle=False,
        num_workers=num_workers,
        drop_last=False,
    )
    return train_loader, val_loader, train_sampler, val_sampler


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
    if dist.is_available() and dist.is_initialized():
        totals = torch.tensor([total_loss, total_count], device=device, dtype=torch.float64)
        dist.all_reduce(totals, op=dist.ReduceOp.SUM)
        total_loss = totals[0].item()
        total_count = int(totals[1].item())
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
    val_bs,
    ema_decay,
    steps_per_log,
    epochs_per_val,
    max_grad_norm,
    dataset_root="./data",
    device=None,
):
    dist_info = _init_distributed()
    if dist_info["distributed"] and torch.cuda.is_available():
        torch.cuda.set_device(dist_info["local_rank"])
        device = torch.device("cuda", dist_info["local_rank"])
    else:
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    seed_all(seed + (dist_info["rank"] if dist_info["distributed"] else 0))

    train_sampler = None
    if dist_info["distributed"]:
        train_loader, val_loader, train_sampler, _ = _load_cifar10_distributed(
            data_root=dataset_root,
            batch_size=total_bs,
            val_batch_size=val_bs,
            rank=dist_info["rank"],
            world_size=dist_info["world_size"],
        )
    else:
        train_loader, val_loader = load_cifar10(
            data_root=dataset_root,
            batch_size=total_bs,
            val_batch_size=val_bs,
        )
    img_shp = next(iter(train_loader))[0].shape[1:]
    bpd_scale_factor = 1.0 / (math.log(2) * np.prod(img_shp))

    dequant_flow, flow = flow_constructor()
    raw_model = FlowModel(dequant_flow, flow).to(device)
    ema = EMA(ema_decay)

    is_main = (not dist_info["distributed"]) or dist_info["rank"] == 0
    if is_main:
        os.makedirs(logdir, exist_ok=True)
        checkpointdir = os.path.join(logdir, "checkpoints")
        os.makedirs(checkpointdir, exist_ok=True)
        logger = TensorBoardOutput(logdir)
    else:
        checkpointdir = None
        logger = None

    # Data-dependent init
    init_bs = min(init_bs, total_bs)
    init_batch = next(iter(train_loader))[0][:init_bs].to(device) * 255.0
    raw_model.train()
    raw_model(init_batch, init=True, dropout_p=dropout_p)
    ema.init(raw_model)

    if dist_info["distributed"]:
        model = DDP(
            raw_model,
            device_ids=[dist_info["local_rank"]] if torch.cuda.is_available() else None,
            output_device=dist_info["local_rank"] if torch.cuda.is_available() else None,
            broadcast_buffers=False,
        )
    else:
        model = raw_model

    optimizer = torch.optim.Adam(model.parameters(), lr=lr_schedule(0))

    step = 0
    for epoch in range(1, 999999):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        
        if epoch % epochs_per_val == 0:
            ema.apply_to(raw_model)
            _run_validation(model, val_loader, bpd_scale_factor, device, logger, step)
            ema.restore(raw_model)
            if is_main:
                state_dict = raw_model.state_dict()
                torch.save(
                    {
                        "model": state_dict,
                        "ema": ema.shadow,
                        "optimizer": optimizer.state_dict(),
                        "step": step,
                        "epoch": epoch,
                    },
                    os.path.join(checkpointdir, f"model_{step}.pt"),
                )
        
        for batch, _ in tqdm(train_loader, file=sys.stdout, disable=False):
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
            ema.update(raw_model)

            if step % steps_per_log == 0:
                if logger is not None:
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


@torch.inference_mode()
def evaluate(*, flow_constructor, seed, restore_checkpoint, batch_size=64, dataset_root="./data", device=None,
             samples_filename=None):
    dist_info = _init_distributed()
    if dist_info["distributed"] and torch.cuda.is_available():
        torch.cuda.set_device(dist_info["local_rank"])
        device = torch.device("cuda", dist_info["local_rank"])
    else:
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    seed_all(seed + (dist_info["rank"] if dist_info["distributed"] else 0))
    if dist_info["distributed"] and dist_info["rank"] != 0:
        dist.barrier()
        return
    _, val_loader = load_cifar10(data_root=dataset_root, batch_size=batch_size, val_batch_size=batch_size)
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
    if dist_info["distributed"]:
        dist.barrier()
