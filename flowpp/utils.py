import random
import time

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

NUMERIC_TYPES = (int, np.int32, np.int64, float, np.float32, np.float64)


class TensorBoardOutput:
    def __init__(self, logdir):
        self.writer = SummaryWriter(logdir)

    def writekvs(self, kvs, step):
        for k, v in kvs:
            if isinstance(v, NUMERIC_TYPES):
                self.writer.add_scalar(k, float(v), step)
            elif isinstance(v, np.ndarray) and v.ndim in (2, 3):
                if v.ndim == 2:
                    img = v[None, :, :]
                else:
                    img = v.transpose(2, 0, 1)
                self.writer.add_image(k, img, step)
        self.writer.flush()
        print(" ".join(
            f"{k}={(v if isinstance(v, int) else float(v)):.5f}" if isinstance(v, NUMERIC_TYPES) else k
            for k, v in kvs
        ))

    def close(self):
        if self.writer:
            self.writer.close()
            self.writer = None


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def tile_imgs(imgs, *, pad_pixels=1, pad_val=255):
    imgs = np.asarray(imgs)
    if imgs.ndim == 4 and imgs.shape[1] in (1, 3):
        imgs = imgs.transpose(0, 2, 3, 1)
    if imgs.ndim == 3:
        imgs = imgs[..., None]
    n, h, w, c = imgs.shape
    ceil_sqrt_n = int(np.ceil(np.sqrt(float(n))))
    imgs = np.pad(
        imgs,
        pad_width=((0, ceil_sqrt_n ** 2 - n), (pad_pixels, pad_pixels), (pad_pixels, pad_pixels), (0, 0)),
        mode="constant",
        constant_values=pad_val,
    )
    h, w = h + 2 * pad_pixels, w + 2 * pad_pixels
    imgs = imgs.reshape(ceil_sqrt_n, ceil_sqrt_n, h, w, c)
    imgs = imgs.transpose(0, 2, 1, 3, 4)
    imgs = imgs.reshape(ceil_sqrt_n * h, ceil_sqrt_n * w, c)
    if pad_pixels > 0:
        imgs = imgs[pad_pixels:-pad_pixels, pad_pixels:-pad_pixels, :]
    if c == 1:
        imgs = imgs[..., 0]
    return imgs
