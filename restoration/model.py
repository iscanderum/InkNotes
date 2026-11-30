"""Небольшая U-Net для очистки страницы.

Та же схема, что у генератора DE-GAN: свёртки вниз, свёртки вверх и
пропуски коротких штрихов. Учим её обычной ошибкой пикселя, без
дискриминатора: на этом объёме он только мешает, а PSNR и F-measure
как раз про пиксель.
"""

from pathlib import Path

import numpy as np
import torch
from torch import nn

WEIGHTS = Path(__file__).resolve().parent / "weights" / "clean_unet.bin"


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class UNet(nn.Module):
    """Серый скан -> логит чернил. 1 на выходе значит «здесь штрих»."""

    def __init__(self, base=16):
        super().__init__()
        self.base = base
        self.down1 = ConvBlock(1, base)
        self.down2 = ConvBlock(base, base * 2)
        self.down3 = ConvBlock(base * 2, base * 4)
        self.down4 = ConvBlock(base * 4, base * 8)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = ConvBlock(base * 8, base * 16)
        self.reduce4 = nn.Conv2d(base * 16, base * 8, 1)
        self.up4 = ConvBlock(base * 16, base * 8)
        self.reduce3 = nn.Conv2d(base * 8, base * 4, 1)
        self.up3 = ConvBlock(base * 8, base * 4)
        self.reduce2 = nn.Conv2d(base * 4, base * 2, 1)
        self.up2 = ConvBlock(base * 4, base * 2)
        self.reduce1 = nn.Conv2d(base * 2, base, 1)
        self.up1 = ConvBlock(base * 2, base)
        self.out = nn.Conv2d(base, 1, 1)

    def _up(self, x, skip, reduce):
        x = nn.functional.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = reduce(x)
        return torch.cat([x, skip], dim=1)

    def forward(self, x):
        skip1 = self.down1(x)
        skip2 = self.down2(self.pool(skip1))
        skip3 = self.down3(self.pool(skip2))
        skip4 = self.down4(self.pool(skip3))
        x = self.bottleneck(self.pool(skip4))
        x = self.up4(self._up(x, skip4, self.reduce4))
        x = self.up3(self._up(x, skip3, self.reduce3))
        x = self.up2(self._up(x, skip2, self.reduce2))
        x = self.up1(self._up(x, skip1, self.reduce1))
        return self.out(x)


def device_of():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model(path=None, device=None):
    path = Path(path or WEIGHTS)
    device = device or device_of()
    blob = torch.load(path, map_location=device, weights_only=False)
    model = UNet(base=int(blob.get("base", 16)))
    model.load_state_dict(blob["state_dict"])
    model.to(device)
    model.eval()
    return model, blob


def _blend_window(tile, overlap):
    ramp = np.ones(tile, np.float32)
    if 0 < overlap < tile:
        ramp[:overlap] = np.linspace(0.25, 1.0, overlap, dtype=np.float32)
        ramp[-overlap:] = np.linspace(1.0, 0.25, overlap, dtype=np.float32)
    return np.outer(ramp, ramp)


@torch.inference_mode()
def predict_page(model, gray, device=None, tile=160, overlap=40, batch_size=8, threshold=0.5):
    """Серая страница uint8 -> чистая страница uint8. Режем на клетки с перекрытием."""
    device = device or next(model.parameters()).device
    model.eval()
    height, width = gray.shape
    tile = int(tile)
    overlap = int(min(overlap, tile // 3))
    step = max(1, tile - overlap)
    ys = list(range(0, max(height - tile, 0) + 1, step)) or [0]
    xs = list(range(0, max(width - tile, 0) + 1, step)) or [0]
    if ys[-1] != max(height - tile, 0):
        ys.append(max(height - tile, 0))
    if xs[-1] != max(width - tile, 0):
        xs.append(max(width - tile, 0))
    window = _blend_window(tile, overlap)
    total = np.zeros((height, width), np.float32)
    weight = np.zeros((height, width), np.float32)
    batch = []
    coords = []

    def flush():
        if not batch:
            return
        tensor = torch.from_numpy(np.stack(batch)[:, None, ...]).to(device)
        probs = torch.sigmoid(model(tensor)).detach().cpu().numpy()[:, 0]
        for (y, x, patch_h, patch_w), prob in zip(coords, probs):
            y2, x2 = y + patch_h, x + patch_w
            total[y:y2, x:x2] += prob[:patch_h, :patch_w] * window[:patch_h, :patch_w]
            weight[y:y2, x:x2] += window[:patch_h, :patch_w]
        batch.clear()
        coords.clear()

    for y in ys:
        for x in xs:
            patch = gray[y : y + tile, x : x + tile]
            patch_h, patch_w = patch.shape
            if patch_h != tile or patch_w != tile:
                canvas = np.full((tile, tile), 255, np.uint8)
                canvas[:patch_h, :patch_w] = patch
                patch = canvas
            batch.append(patch.astype(np.float32) / 255.0)
            coords.append((y, x, patch_h, patch_w))
            if len(batch) >= batch_size:
                flush()
    flush()
    ink = (total / np.maximum(weight, 1e-6)) >= threshold
    return np.where(ink, np.uint8(0), np.uint8(255))
