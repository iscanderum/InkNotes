"""Остаточная сеть для рукописных нотных знаков.

Картинка идёт через несколько блоков: каждый учит добавку к уже найденному,
а не рисует ответ с нуля. В конце — одно число на класс (логит).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
from torch import nn

from config import CHECKPOINT_PATH, CLASS_SLUGS, IMAGE_SIZE


class ResidualBlock(nn.Module):
    """Две свёртки плюс обходная дорожка. Сеть учит поправку, а не весь ответ заново."""

    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        if stride == 1 and in_channels == out_channels:
            self.skip = nn.Identity()
        else:
            self.skip = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(self.conv(x) + self.skip(x))


def _stage(in_channels, out_channels, count, stride):
    blocks = [ResidualBlock(in_channels, out_channels, stride)]
    for _ in range(count - 1):
        blocks.append(ResidualBlock(out_channels, out_channels))
    return nn.Sequential(*blocks)


class NoteCNN(nn.Module):
    def __init__(self, num_classes=len(CLASS_SLUGS)):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 48, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(),
        )
        self.stages = nn.Sequential(
            _stage(48, 48, 2, stride=1),
            _stage(48, 96, 2, stride=2),
            _stage(96, 192, 2, stride=2),
            _stage(192, 256, 2, stride=2),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(0.2)
        self.classifier = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.stages(x)
        x = self.pool(x).flatten(1)
        return self.classifier(self.dropout(x))


def load_trained(path=None, device=None):
    """Прочитать веса. В файле лежит словарь, не только тензоры, поэтому weights_only=False."""
    path = Path(path or CHECKPOINT_PATH)
    if not path.is_file():
        raise SystemExit(f"Нет файла весов {path}. Сначала выполните: python train.py")
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    saved_size = checkpoint.get("image_size")
    if saved_size is not None and saved_size != IMAGE_SIZE:
        raise SystemExit(
            f"Веса обучены на {saved_size}×{saved_size}, а в config.py сейчас {IMAGE_SIZE}. "
            "Запустите python train.py ещё раз."
        )
    classes = checkpoint.get("classes", CLASS_SLUGS)
    model = NoteCNN(num_classes=len(classes))
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    model.eval()
    return model, checkpoint, device


if __name__ == "__main__":
    net = NoteCNN()
    sample = torch.zeros(2, 1, IMAGE_SIZE, IMAGE_SIZE)
    logits = net(sample)
    params = sum(p.numel() for p in net.parameters())
    print(net)
    print(f"Выход: {tuple(logits.shape)}  (партия, число классов)")
    print(f"Обучаемых параметров: {params}")
