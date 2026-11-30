"""Чтение одного стана целиком: картинка -> последовательность знаков.

Как у PrIMuS (Кальво-Сарагоса, Рисо): свёртка, затем рекуррентная сеть и CTC.
Цель — agnostic-знаки (ключ, длительность, позиция на линейке), не файл для Sibelius.

На этом компьютере нет видеокарты, поэтому обычный запуск — проба:
1600 учебных станов, 200 проверки, 400 отложенного теста. Полные 87 тысяч,
Camera-PrIMuS, GrandStaff и OLiMPiC считаются на NVIDIA:

    python staff_reader.py fetch --corpus all
    python staff_reader.py train --full --epochs 25

Архивы лежат в data/ и в git не входят. PrIMuS — для исследований, цитировать
статью. Camera-PrIMuS то же. GrandStaff на Hugging Face — MIT. OLiMPiC и
GrandStaff-LMX — CC BY-SA. Smashcima на стилях MUSCIMA++ наследует CC BY-NC-SA.
"""

import argparse
import hashlib
import json
import os
import random
import tarfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageOps

from config import CHECKPOINT_DIR, RAW_DIR, SEED

HEIGHT = 64
PRIMUS_TGZ = RAW_DIR / "primus" / "primus.tgz"
STAFF_DIR = RAW_DIR / "primus" / "staff"
CHECKPOINT = CHECKPOINT_DIR / "staff_crnn.pt"
PROBE_TRAIN = 1600
PROBE_VAL = 200
PROBE_TEST = 400

# Следующие корпуса качает fetch. Здесь они не распаковываются: проба читает PrIMuS.
CORPORA = {
    "primus": "https://grfia.dlsi.ua.es/primus/packages/primusCalvoRizoAppliedSciences2018.tgz",
    "camera": "https://grfia.dlsi.ua.es/primus/packages/CameraPrIMuS.tgz",
    "grandstaff": "https://grfia.dlsi.ua.es/musicdocs/grandstaff.tgz",
    "olimpic-synthetic": "https://github.com/ufal/olimpic-icdar24/releases/download/datasets/olimpic-1.0-synthetic.2024-02-12.tar.gz",
    "olimpic-scanned": "https://github.com/ufal/olimpic-icdar24/releases/download/datasets/olimpic-1.0-scanned.2024-02-12.tar.gz",
    "grandstaff-lmx": "https://github.com/ufal/olimpic-icdar24/releases/download/datasets/grandstaff-lmx.2024-02-12.tar.gz",
}


def split_of(stem):
    """5% тест, 5% проверка, остальное учёба. Хеш стабильный, не зависит от процесса."""
    digest = int(hashlib.md5(stem.encode("utf-8")).hexdigest()[:8], 16)
    slot = digest % 20
    if slot == 0:
        return "test"
    if slot == 1:
        return "val"
    return "train"


def levenshtein(left, right, sub_cost):
    if not left:
        return len(right)
    if not right:
        return len(left)
    previous = list(range(len(right) + 1))
    for i, item in enumerate(left, start=1):
        current = [i]
        for j, other in enumerate(right, start=1):
            replace = previous[j - 1] + (0 if item == other else sub_cost)
            insert = current[j - 1] + 1
            delete = previous[j] + 1
            current.append(min(replace, insert, delete))
        previous = current
    return previous[-1]


def sequence_scores(guessed, truth):
    """SER и OMR-NED. Ниже — лучше.

    SER — доля правок (замена стоит 1) от длины ответа-эталона.
    OMR-NED по формуле из arXiv:2506.10488: замена считается как удаление
    плюс вставка, делитель — число знаков в ответе и в эталоне.
    Здесь знаки — токены agnostic, не разбор kern в MusicDiff.
    """
    edits = 0
    expanded = 0
    ref_len = 0
    hyp_len = 0
    for pred, gold in zip(guessed, truth):
        edits += levenshtein(pred, gold, 1)
        expanded += levenshtein(pred, gold, 2)
        ref_len += len(gold)
        hyp_len += len(pred)
    ser = edits / ref_len if ref_len else 0.0
    ned = expanded / (hyp_len + ref_len) if hyp_len + ref_len else 0.0
    return ser, ned


def _check_metrics():
    ser, ned = sequence_scores([["a", "b"]], [["a", "c"]])
    if abs(ser - 0.5) > 1e-9 or abs(ned - 0.5) > 1e-9:
        raise SystemExit(f"метрика сломалась: SER {ser}, OMR-NED {ned}")
    ser, ned = sequence_scores([["a", "b"]], [["a", "b"]])
    if ser or ned:
        raise SystemExit("одинаковые строки должны давать ноль")


def _conv_length(width):
    for _ in range(3):
        width = (width + 2 - 3) // 2 + 1
    return max(1, width)


class StaffCRNN(nn.Module):
    def __init__(self, n_symbols):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, 3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 96, 3, stride=2, padding=1),
            nn.BatchNorm2d(96),
            nn.ReLU(inplace=True),
        )
        self.rnn = nn.GRU(96 * 8, 192, batch_first=True, bidirectional=True)
        self.head = nn.Linear(384, n_symbols)

    def forward(self, image, lengths):
        feat = self.conv(image)
        if feat.shape[2] != 8:
            raise RuntimeError(f"высота карты {feat.shape[2]}, ждала 8")
        batch, channels, _, time = feat.shape
        feat = feat.permute(0, 3, 1, 2).reshape(batch, time, channels * 8)
        packed = nn.utils.rnn.pack_padded_sequence(feat, lengths, batch_first=True, enforce_sorted=False)
        seq, _ = self.rnn(packed)
        seq, _ = nn.utils.rnn.pad_packed_sequence(seq, batch_first=True, total_length=time)
        return self.head(seq)


def tokens_of(text):
    return [piece for piece in text.replace("\n", "\t").split("\t") if piece.strip()]


def load_ink(path):
    """Чернила около 1. Полярность — по рамке кадра, до приведения высоты к 64."""
    image = Image.open(path).convert("L")
    pixels = np.asarray(image)
    border = np.concatenate((pixels[0], pixels[-1], pixels[:, 0], pixels[:, -1]))
    if np.median(border) < 128:
        image = ImageOps.invert(image)
    ratio = HEIGHT / image.height
    width = max(1, int(round(image.width * ratio)))
    image = image.resize((width, HEIGHT), Image.Resampling.BILINEAR)
    gray = np.asarray(image, dtype=np.float32) / 255.0
    return torch.from_numpy(1.0 - gray).unsqueeze(0)


def _keep(name):
    base = Path(name).name
    return not base.startswith("._") and (base.endswith(".png") or base.endswith(".agnostic"))


def _read_labels(archive):
    labels = {}
    for item in archive:
        if not item.isfile() or not item.name.endswith(".agnostic") or not _keep(item.name):
            continue
        text = archive.extractfile(item).read().decode("utf-8", errors="replace")
        labels[Path(item.name).stem] = tokens_of(text)
    return labels


def materialize(full):
    """Достать из архива нужные станы. Тест в учёбу не попадает."""
    if not PRIMUS_TGZ.is_file():
        raise SystemExit(f"Нет {PRIMUS_TGZ}. Сначала: python staff_reader.py fetch --corpus primus")
    STAFF_DIR.mkdir(parents=True, exist_ok=True)
    index_path = STAFF_DIR / "index.json"
    if index_path.is_file() and not full:
        index = json.loads(index_path.read_text())
        if not index.get("full") and index.get("test") and (STAFF_DIR / f"{index['test'][0]}.png").is_file():
            return index
    with tarfile.open(PRIMUS_TGZ) as archive:
        labels = _read_labels(archive)
    buckets = {"train": [], "val": [], "test": []}
    for stem in labels:
        buckets[split_of(stem)].append(stem)
    for name in buckets:
        buckets[name].sort()
    # Словарь со всей учебной части, даже если картинок в пробе меньше.
    vocab = sorted({token for stem in buckets["train"] for token in labels[stem]})
    if not full:
        buckets["train"] = buckets["train"][:PROBE_TRAIN]
        buckets["val"] = buckets["val"][:PROBE_VAL]
        buckets["test"] = buckets["test"][:PROBE_TEST]
    wanted = set(buckets["train"] + buckets["val"] + buckets["test"])
    with tarfile.open(PRIMUS_TGZ) as archive:
        for item in archive:
            if not item.isfile() or not _keep(item.name):
                continue
            stem = Path(item.name).stem
            if stem not in wanted:
                continue
            dest = STAFF_DIR / f"{stem}{Path(item.name).suffix}"
            if dest.is_file():
                continue
            dest.write_bytes(archive.extractfile(item).read())
    index = {
        "train": buckets["train"],
        "val": buckets["val"],
        "test": buckets["test"],
        "vocab": vocab,
        "full": full,
    }
    index_path.write_text(json.dumps(index))
    return index


def collate(items):
    width = max(image.shape[-1] for image, _ in items)
    images = torch.zeros(len(items), 1, HEIGHT, width)
    lengths = []
    targets = []
    target_lengths = []
    for row, (image, seq) in enumerate(items):
        images[row, :, :, : image.shape[-1]] = image
        lengths.append(_conv_length(image.shape[-1]))
        targets.extend(seq)
        target_lengths.append(len(seq))
    return images, torch.tensor(lengths), torch.tensor(targets, dtype=torch.long), torch.tensor(target_lengths)


def decode(logits, lengths):
    chosen = logits.argmax(dim=-1).tolist()
    rows = []
    for row, length in zip(chosen, lengths):
        text = []
        previous = 0
        for index in row[:length]:
            if index != 0 and index != previous:
                text.append(index)
            previous = index
        rows.append(text)
    return rows


def ctc_steps(tokens):
    repeats = sum(left == right for left, right in zip(tokens, tokens[1:]))
    return len(tokens) + repeats


def run_epoch(model, stems, vocab, optimizer, device, batch_size):
    train = optimizer is not None
    model.train(train)
    ids = {token: index + 1 for index, token in enumerate(vocab)}
    order = stems[:]
    if train:
        random.shuffle(order)
    total_loss = 0.0
    steps = 0
    skipped = 0
    guessed, truth = [], []
    criterion = nn.CTCLoss(blank=0)
    for start in range(0, len(order), batch_size):
        chunk = order[start : start + batch_size]
        items = []
        raw_tokens = []
        for stem in chunk:
            tokens = tokens_of((STAFF_DIR / f"{stem}.agnostic").read_text(encoding="utf-8"))
            if not tokens:
                raise SystemExit(f"Пустая разметка стана: {stem}")
            if train and any(token not in ids for token in tokens):
                raise SystemExit(f"Разметка учебного стана {stem} содержит токен вне словаря.")
            seq = [ids[token] for token in tokens if token in ids]
            image = load_ink(STAFF_DIR / f"{stem}.png")
            if train and _conv_length(image.shape[-1]) < ctc_steps(seq):
                skipped += 1
                continue
            items.append((image, seq))
            raw_tokens.append(tokens)
        if not items:
            continue
        images, lengths, targets, target_lengths = collate(items)
        images = images.to(device)
        logits = model(images, lengths)
        if train:
            log_probs = torch.log_softmax(logits, dim=-1).permute(1, 0, 2)
            loss = criterion(log_probs, targets.to(device), lengths, target_lengths)
            if not torch.isfinite(loss).item():
                raise SystemExit("CTC вернула NaN или бесконечность. Веса этого шага не обновлены.")
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
            optimizer.step()
            total_loss += float(loss.detach())
            steps += 1
        if not train and not torch.isfinite(logits).all().item():
            raise SystemExit("Модель вернула NaN или бесконечность при оценке.")
        with torch.inference_mode():
            pred = decode(logits.detach().cpu(), lengths.tolist())
        for row, gold in zip(pred, raw_tokens):
            guessed.append([vocab[index - 1] for index in row if 0 < index <= len(vocab)])
            truth.append(gold)
    if not truth:
        raise SystemExit(f"Не обработано ни одного стана. Пропущено: {skipped}.")
    ser, ned = sequence_scores(guessed, truth)
    return total_loss / max(1, steps), ser, ned, len(truth), skipped


def check_split(index):
    for split in ("train", "val", "test"):
        if not index.get(split):
            raise SystemExit(f"Пустая выборка: {split}")
        if any(split_of(stem) != split for stem in index[split]):
            raise SystemExit(f"Ошибка разделения станов в выборке {split}.")


def train(full, epochs, batch_size, lr, resume=False):
    _check_metrics()
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        device_name = torch.cuda.get_device_name(0)
    else:
        device_name = "процессор"
    if batch_size is None:
        if device.type != "cuda":
            batch_size = 8
        else:
            gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
            batch_size = 8 if gb < 6 else 32
    print(f"Устройство: {device_name} ({device}), пачка {batch_size}")
    if device.type != "cuda" and full:
        print("Полные 87 тысяч на процессоре не считаю: слишком долго. Уберите --full или запустите на NVIDIA.")
        full = False
    index = materialize(full)
    check_split(index)
    print(
        f"станов: учёба {len(index['train'])}, проверка {len(index['val'])}, "
        f"тест {len(index['test'])}, знаков в словаре {len(index['vocab'])}"
    )
    if not full:
        print("Это проба, не полный PrIMuS. На видеокарте: python staff_reader.py train --full --epochs 25")
    model = StaffCRNN(len(index["vocab"]) + 1).to(device)
    best = 1.1
    if resume and CHECKPOINT.is_file():
        blob = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
        if blob.get("full", full) != full:
            raise SystemExit("Сохранённые веса получены в другом режиме. Отключите --resume.")
        if blob["vocab"] != index["vocab"]:
            raise SystemExit("словарь в весах не совпадает с пробой, уберите --resume")
        model.load_state_dict(blob["model"])
        best = float(blob["val_ser"])
        print(f"продолжаю с проверки SER {best:.1%}")
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, epochs + 1):
        loss, ser, ned, seen, skipped = run_epoch(
            model, index["train"], index["vocab"], optimizer, device, batch_size
        )
        with torch.inference_mode():
            _, val_ser, val_ned, val_seen, val_skipped = run_epoch(
                model, index["val"], index["vocab"], None, device, batch_size
            )
        print(
            f"эпоха {epoch}/{epochs}  loss {loss:.3f}  учёба SER {ser:.1%} OMR-NED {ned:.1%} ({seen}, пропуск {skipped})  "
            f"проверка SER {val_ser:.1%} OMR-NED {val_ned:.1%} ({val_seen}, пропуск {val_skipped})",
            flush=True,
        )
        if val_ser < best:
            best = val_ser
            torch.save(
                {"model": model.state_dict(), "vocab": index["vocab"], "val_ser": best, "full": full},
                CHECKPOINT,
            )
    print(f"лучшая проверка SER {best:.1%}, файл {CHECKPOINT}")


def evaluate(batch_size):
    _check_metrics()
    if not CHECKPOINT.is_file():
        raise SystemExit(f"Нет весов {CHECKPOINT}. Сначала python staff_reader.py train")
    blob = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    index_path = STAFF_DIR / "index.json"
    if not index_path.is_file():
        raise SystemExit("Нет списка станов. Сначала python staff_reader.py train")
    index = json.loads(index_path.read_text())
    check_split(index)
    if blob.get("full", index.get("full")) != index.get("full"):
        raise SystemExit("Режим весов и сохранённой тестовой выборки не совпадает.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = StaffCRNN(len(blob["vocab"]) + 1).to(device)
    model.load_state_dict(blob["model"])
    if batch_size is None:
        if device.type != "cuda":
            batch_size = 8
        else:
            gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
            batch_size = 8 if gb < 6 else 32
    _, ser, ned, seen, skipped = run_epoch(model, index["test"], blob["vocab"], None, device, batch_size)
    print(f"отложенный тест, станов {seen}, пропущено слишком длинных {skipped}")
    print(f"SER {ser:.1%}  (доля правок, ниже лучше)")
    print(f"OMR-NED {ned:.1%}  (вставки и удаления к сумме длин, ниже лучше)")
    return ser, ned


def fetch(names):
    import subprocess

    dest_dir = RAW_DIR / "stage3"
    dest_dir.mkdir(parents=True, exist_ok=True)
    if "all" in names:
        names = list(CORPORA)
    for name in names:
        if name not in CORPORA:
            raise SystemExit(f"неизвестный корпус {name}. Можно: {', '.join(CORPORA)}, all")
        url = CORPORA[name]
        filename = url.rstrip("/").split("/")[-1]
        dest = PRIMUS_TGZ if name == "primus" else dest_dir / filename
        if dest.is_file() and dest.stat().st_size > 1_000_000:
            print(f"уже есть {dest}")
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        print(f"качаю {name}")
        curl = "curl.exe" if os.name == "nt" else "curl"
        subprocess.check_call([curl, "-L", "--fail", "--retry", "3", "-o", str(dest), url])
        print(f"готово {dest}")


def main():
    parser = argparse.ArgumentParser(description="Чтение одного нотного стана")
    parser.add_argument("command", choices=("train", "eval", "fetch"))
    parser.add_argument("--full", action="store_true", help="все станы PrIMuS, а не проба")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--corpus", action="append", default=[], help="для fetch: primus, camera, grandstaff, olimpic-synthetic, olimpic-scanned, grandstaff-lmx, all")
    args = parser.parse_args()
    if args.command == "fetch":
        fetch(args.corpus or ["primus"])
    elif args.command == "train":
        train(args.full, args.epochs, args.batch_size, args.lr, resume=args.resume)
    else:
        evaluate(args.batch_size)


if __name__ == "__main__":
    main()
