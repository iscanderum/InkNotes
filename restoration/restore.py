"""Восстановить папку сканов.

    python restoration/restore.py входная_папка выходная_папка

Без флага берётся сеть, если веса уже лежат рядом, иначе классический
конвейер. Сканы филармонии в репозиторий не кладём: только читаем вход
и пишем результат.
"""

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for _entry in (str(ROOT), str(HERE)):
    while _entry in sys.path:
        sys.path.remove(_entry)
    sys.path.insert(0, _entry)

from classical import IMAGE_SUFFIXES, _rotate, estimate_skew, read_gray, restore_classical
from model import WEIGHTS, load_model, predict_page


def restore_network(image, model, deskew=True, **predict_kwargs):
    gray = read_gray(image)
    angle = 0.0
    if deskew:
        angle = estimate_skew(gray)
        if abs(angle) >= 0.12:
            gray = _rotate(gray, angle, expand=True)
        else:
            angle = 0.0
    tile = int(predict_kwargs.pop("tile", 160))
    cleaned = predict_page(model, gray, tile=tile, overlap=max(16, tile // 4), **predict_kwargs)
    return cleaned, {"angle": angle}


def choose_method(method, weights):
    if method == "auto":
        return "unet" if Path(weights).is_file() else "classical"
    if method == "unet" and not Path(weights).is_file():
        raise SystemExit(f"Нет весов сети: {weights}. Сначала: python restoration/train_net.py")
    return method


def restore_folder(in_dir, out_dir, method="auto", weights=WEIGHTS, deskew=True):
    in_dir = Path(in_dir)
    out_dir = Path(out_dir)
    if not in_dir.is_dir():
        raise SystemExit(f"Нет папки: {in_dir}")
    files = [path for path in sorted(in_dir.iterdir()) if path.suffix.lower() in IMAGE_SUFFIXES]
    if not files:
        raise SystemExit(f"В {in_dir} нет картинок")
    method = choose_method(method, weights)
    model = None
    tile = 160
    if method == "unet":
        model, blob = load_model(weights)
        tile = int(blob.get("patch", 160))
        print(f"Сеть, веса {weights}", flush=True)
    else:
        print("Классический конвейер", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = 0
    for path in files:
        try:
            if method == "classical":
                cleaned, info = restore_classical(path, deskew=deskew)
            else:
                cleaned, info = restore_network(path, model, deskew=deskew, tile=tile)
        except Exception as exc:
            print(f"{path.name}: пропуск ({exc})", flush=True)
            continue
        destination = out_dir / f"{path.stem}.png"
        from PIL import Image

        Image.fromarray(cleaned, mode="L").save(destination)
        print(f"{path.name} -> {destination.name}, наклон {info['angle']:+.2f}°", flush=True)
        saved += 1
    if saved == 0:
        raise SystemExit("Ни один файл не восстановлен")
    print(f"Готово: {saved} файлов в {out_dir}")
    return saved


def main():
    parser = argparse.ArgumentParser(description="Восстановить сканы рукописных нот")
    parser.add_argument("in_dir", type=Path)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--method", choices=("auto", "classical", "unet"), default="auto")
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument("--no-deskew", action="store_true", help="не выравнивать наклон")
    args = parser.parse_args()
    restore_folder(args.in_dir, args.out_dir, method=args.method, weights=args.weights, deskew=not args.no_deskew)


if __name__ == "__main__":
    main()
