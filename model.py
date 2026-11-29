"""Маленькая свёрточная сеть: картинка 40×40 -> оценка каждого класса.

Логит — сырое число до превращения в вероятность. Чем оно больше, тем класс вероятнее.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
from torch import nn

from config import CHECKPOINT_PATH, CLASS_SLUGS, IMAGE_SIZE


class NoteCNN(nn.Module):
    def __init__(self, num_classes=len(CLASS_SLUGS)):
        super().__init__()
        if IMAGE_SIZE % 4 != 0:
            raise ValueError("IMAGE_SIZE должен делиться на 4: два раза уменьшаем картинку вдвое")
        self.features = nn.Sequential(
            # padding=1 сохраняет ширину: 40x40 остаётся 40x40.
            nn.Conv2d(1, 8, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 20x20
            nn.Conv2d(8, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 10x10
        )
        flat = 16 * (IMAGE_SIZE // 4) * (IMAGE_SIZE // 4)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat, 32),
            nn.ReLU(),
            nn.Linear(32, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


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
