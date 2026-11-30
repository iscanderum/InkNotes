"""Дообучение чтения стана на рукописях этапа 4а.

Старт — веса этапа 3 (staff_crnn.pt). Новые токены дописываются в конец
словаря, старые строки головы копируются, свежие получают обычную
инициализацию. Оптимизатор при этом начинается заново: форма головы другая.

Повторный запуск продолжает staff_crnn_stage4.pt. На Colab данные лежат в
/content, на Диск пишутся только веса и метрики.
"""

import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

SEED = 42
HEIGHT = 64
HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("INKNOTES_STAGE4_DATA", HERE / "data" / "raw" / "stage4" / "prepared"))
OUT = Path(os.environ.get("INKNOTES_STAGE4_OUT", HERE / "checkpoints"))
CHECKPOINT = OUT / "staff_crnn_stage4.pt"
METRICS = OUT / "metrics_stage4.json"
MINI = os.environ.get("INKNOTES_MINI") == "1"
EPOCHS = int(os.environ.get("INKNOTES_EPOCHS", "1" if MINI else "12"))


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
            current.append(min(replace, current[j - 1] + 1, previous[j] + 1))
        previous = current
    return previous[-1]


def sequence_scores(guessed, truth):
    edits = expanded = ref_len = hyp_len = 0
    for pred, gold in zip(guessed, truth):
        edits += levenshtein(pred, gold, 1)
        expanded += levenshtein(pred, gold, 2)
        ref_len += len(gold)
        hyp_len += len(pred)
    ser = edits / ref_len if ref_len else 0.0
    ned = expanded / (hyp_len + ref_len) if hyp_len + ref_len else 0.0
    return ser, ned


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

    def forward(self, image):
        feat = self.conv(image)
        if feat.shape[2] != 8:
            raise RuntimeError(f"высота карты {feat.shape[2]}, ждала 8")
        batch, channels, _, time = feat.shape
        feat = feat.permute(0, 3, 1, 2).reshape(batch, time, channels * 8)
        seq, _ = self.rnn(feat)
        return self.head(seq)


def load_ink(path):
    image = Image.open(path).convert("L")
    ratio = HEIGHT / image.height
    width = max(1, int(round(image.width * ratio)))
    image = image.resize((width, HEIGHT), Image.Resampling.BILINEAR)
    gray = np.asarray(image, dtype=np.float32) / 255.0
    ink = 1.0 - gray if float(gray.mean()) > 0.5 else gray
    return torch.from_numpy(ink).unsqueeze(0)


def _read_rows():
    path = DATA / "samples.jsonl"
    if not path.is_file():
        raise SystemExit(f"Нет {path}. Сначала: python stage4_convert.py prepare")
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        image = Path(row["image"])
        if not image.is_absolute():
            image = (path.parent / image).resolve()
        row["image"] = image
        row["tokens"] = list(row["tokens"])
        if image.is_file() and row["tokens"]:
            rows.append(row)
    if not rows:
        raise SystemExit(f"В {path} нет пригодных образцов")
    return rows


def _mini_slice(rows):
    def usable(row):
        return 2 <= len(row["tokens"]) <= 40

    train = [row for row in rows if row["split"] == "train" and usable(row)]
    synth = [row for row in train if row["corpus"] == "synth"][:6]
    rest = [row for row in train if row["corpus"] != "synth"][:18]
    val = [row for row in rows if row["split"] == "val" and usable(row)][:6]
    test = [row for row in rows if row["split"] == "test" and usable(row)][:6]
    return synth + rest, val, test


def _split_rows(rows):
    if MINI:
        return _mini_slice(rows)
    buckets = {"train": [], "val": [], "test": []}
    for row in rows:
        if row["split"] in buckets:
            buckets[row["split"]].append(row)
    return buckets["train"], buckets["val"], buckets["test"]


def _vocab_from(train_rows, base):
    vocab = list(base or [])
    known = set(vocab)
    extra = set()
    for row in train_rows:
        extra.update(token for token in row["tokens"] if token not in known)
    vocab.extend(sorted(extra))
    return vocab


def _stage3_path():
    candidates = [
        os.environ.get("INKNOTES_STAGE3"),
        "/content/drive/MyDrive/InkNotes/staff_crnn.pt",
        str(HERE / "checkpoints" / "staff_crnn.pt"),
    ]
    for item in candidates:
        if item and Path(item).is_file():
            return Path(item)
    return None


def _grow(old_state, old_vocab, new_vocab):
    model = StaffCRNN(len(new_vocab) + 1)
    state = model.state_dict()
    with torch.no_grad():
        for key, value in old_state.items():
            if key in ("head.weight", "head.bias"):
                continue
            if key in state and state[key].shape == value.shape:
                state[key].copy_(value)
        old_n = len(old_vocab) + 1
        if tuple(old_state["head.weight"].shape) != (old_n, state["head.weight"].shape[1]):
            raise SystemExit("голова этапа 3 не совпадает со словарём в файле весов")
        state["head.weight"][:old_n].copy_(old_state["head.weight"])
        state["head.bias"][:old_n].copy_(old_state["head.bias"])
    model.load_state_dict(state)
    return model


def _load_rows_image(row):
    return load_ink(row["image"])


def collate(items):
    width = max(image.shape[-1] for image, _seq in items)
    images = torch.zeros(len(items), 1, HEIGHT, width)
    lengths = []
    targets = []
    target_lengths = []
    for row_index, (image, seq) in enumerate(items):
        images[row_index, :, :, : image.shape[-1]] = image
        lengths.append(_conv_length(image.shape[-1]))
        targets.extend(seq)
        target_lengths.append(len(seq))
    return images, torch.tensor(lengths), torch.tensor(targets, dtype=torch.long), torch.tensor(target_lengths)


def decode(logits):
    rows = []
    for row in logits.argmax(dim=-1).tolist():
        text = []
        previous = 0
        for index in row:
            if index != 0 and index != previous:
                text.append(index)
            previous = index
        rows.append(text)
    return rows


def run_epoch(model, rows, vocab, optimizer, device, batch_size):
    train = optimizer is not None
    model.train(train)
    ids = {token: index + 1 for index, token in enumerate(vocab)}
    order = rows[:]
    if train:
        random.shuffle(order)
    criterion = nn.CTCLoss(blank=0, zero_infinity=True)
    total = 0.0
    steps = 0
    skipped = 0
    guessed, truth, corpora = [], [], []
    for start in range(0, len(order), batch_size):
        chunk = order[start : start + batch_size]
        items = []
        raw = []
        chunk_corpora = []
        for row in chunk:
            seq = [ids[token] for token in row["tokens"] if token in ids]
            if not seq:
                continue
            image = _load_rows_image(row)
            if _conv_length(image.shape[-1]) < len(seq):
                skipped += 1
                continue
            items.append((image, seq))
            raw.append(row["tokens"])
            chunk_corpora.append(row.get("corpus", ""))
        if not items:
            continue
        images, lengths, targets, target_lengths = collate(items)
        images = images.to(device)
        lengths = lengths.to(device)
        targets = targets.to(device)
        target_lengths = target_lengths.to(device)
        logits = model(images)
        log_probs = torch.log_softmax(logits, dim=-1).permute(1, 0, 2)
        loss = criterion(log_probs, targets, lengths, target_lengths)
        if train:
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
        total += float(loss.detach())
        steps += 1
        if train and (steps == 1 or steps % 10 == 0):
            print(f"  шаг {steps}, loss {float(loss.detach()):.3f}", flush=True)
        with torch.inference_mode():
            pred = decode(logits.detach().cpu())
        for guess, gold, corpus in zip(pred, raw, chunk_corpora):
            guessed.append([vocab[index - 1] for index in guess if 0 < index <= len(vocab)])
            truth.append(gold)
            corpora.append(corpus)
    ser, ned = sequence_scores(guessed, truth)
    by_corpus = {}
    for corpus in sorted(set(corpora)):
        pairs = [(guess, gold) for guess, gold, name in zip(guessed, truth, corpora) if name == corpus]
        if pairs:
            by_corpus[corpus] = {
                "ser": sequence_scores([item[0] for item in pairs], [item[1] for item in pairs])[0],
                "staves": len(pairs),
            }
    return total / max(1, steps), ser, ned, len(truth), skipped, by_corpus


def _atomic_torch(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def _atomic_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _device():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        return device, torch.cuda.get_device_name(0)
    return device, "процессор"


def _leak_check(train_rows, test_rows):
    train_docs = {(row["corpus"], row["document"]) for row in train_rows}
    leaked = [row for row in test_rows if (row["corpus"], row["document"]) in train_docs]
    if leaked:
        raise SystemExit(f"тест пересекается с учёбой: {leaked[0]['document']}")


def train():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    torch.set_num_threads(4)
    device, name = _device()
    batch_size = 16 if device.type == "cuda" else 4
    print(f"Устройство: {name} ({device}), пачка {batch_size}, эпох {EPOCHS}, мини {MINI}", flush=True)
    rows = _read_rows()
    train_rows, val_rows, test_rows = _split_rows(rows)
    _leak_check(train_rows, test_rows)
    if not train_rows or not val_rows:
        raise SystemExit(f"пустая выборка: учёба {len(train_rows)}, проверка {len(val_rows)}, тест {len(test_rows)}")
    print(
        f"станов: учёба {len(train_rows)}, проверка {len(val_rows)}, тест {len(test_rows)}",
        flush=True,
    )
    done = 0
    best = 1.1
    best_ned = 1.1
    best_state = None
    history = []
    optimizer = None
    if CHECKPOINT.is_file():
        blob = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
        vocab = _vocab_from(train_rows, blob.get("vocab"))
        if vocab == blob.get("vocab"):
            model = StaffCRNN(len(vocab) + 1)
            model.load_state_dict(blob["model"])
            optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
            if blob.get("optimizer"):
                optimizer.load_state_dict(blob["optimizer"])
            done = int(blob.get("epoch", 0))
            best = float(blob.get("best_val_ser", 1.1))
            best_ned = float(blob.get("best_val_ned", 1.1))
            best_state = blob.get("best_model")
            history = list(blob.get("history", []))
            print(f"продолжаю этап 4а с эпохи {done}, лучшая проверка SER {best:.1%}", flush=True)
        else:
            model = _grow(blob["model"], blob["vocab"], vocab)
            print(f"словарь этапа 4а вырос с {len(blob['vocab'])} до {len(vocab)}", flush=True)
    else:
        stage3 = _stage3_path()
        if stage3 is not None:
            blob = torch.load(stage3, map_location="cpu", weights_only=False)
            old_vocab = list(blob["vocab"])
            vocab = _vocab_from(train_rows, old_vocab)
            model = _grow(blob.get("best_model") or blob["model"], old_vocab, vocab)
            print(
                f"старт с этапа 3: {stage3}, словарь {len(old_vocab)} → {len(vocab)}",
                flush=True,
            )
        else:
            vocab = _vocab_from(train_rows, [])
            model = StaffCRNN(len(vocab) + 1)
            print(f"весов этапа 3 нет рядом, учусь с нуля, словарь {len(vocab)}", flush=True)
    model = model.to(device)
    if optimizer is not None:
        # После переноса на устройство параметры другие, состояние оптимизатора то же.
        saved = optimizer.state_dict()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
        optimizer.load_state_dict(saved)
    else:
        came_from_stage3 = _stage3_path() is not None or CHECKPOINT.is_file()
        lr = 1e-4 if came_from_stage3 else 1e-3
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        print(f"шаг обучения {lr}", flush=True)
    if done >= EPOCHS:
        print(f"уже сделано {done} из {EPOCHS}", flush=True)
        _write_metrics(done, best, best_ned, history, None, vocab)
        return
    for epoch in range(done + 1, EPOCHS + 1):
        random.seed(SEED + epoch)
        loss, ser, ned, seen, skipped, _by = run_epoch(model, train_rows, vocab, optimizer, device, batch_size)
        with torch.inference_mode():
            _loss, val_ser, val_ned, val_seen, val_skipped, _val_by = run_epoch(
                model, val_rows, vocab, None, device, batch_size
            )
        history.append(
            {
                "epoch": epoch,
                "loss": loss,
                "train_ser": ser,
                "train_ned": ned,
                "val_ser": val_ser,
                "val_ned": val_ned,
            }
        )
        print(
            f"эпоха {epoch}/{EPOCHS}  loss {loss:.3f}  учёба SER {ser:.1%} OMR-NED {ned:.1%} ({seen}, пропуск {skipped})  "
            f"проверка SER {val_ser:.1%} OMR-NED {val_ned:.1%} ({val_seen}, пропуск {val_skipped})",
            flush=True,
        )
        state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        if val_ser < best:
            best = val_ser
            best_ned = val_ned
            best_state = state
        _atomic_torch(
            CHECKPOINT,
            {
                "model": state,
                "best_model": best_state,
                "optimizer": optimizer.state_dict(),
                "epoch": epoch,
                "best_val_ser": best,
                "best_val_ned": best_ned,
                "vocab": vocab,
                "history": history,
                "mini": MINI,
                "device": name,
                "stage": 4,
            },
        )
        _write_metrics(epoch, best, best_ned, history, None, vocab)
    print(f"обучение дошло до эпохи {EPOCHS}, лучшая проверка SER {best:.1%}", flush=True)
    evaluate()


def _write_metrics(epoch, best, best_ned, history, test, vocab):
    _atomic_json(
        METRICS,
        {
            "epoch": epoch,
            "epochs_planned": EPOCHS,
            "mini": MINI,
            "best_val_ser": best,
            "best_val_ned": best_ned,
            "history": history,
            "test": test,
            "checkpoint": str(CHECKPOINT),
            "vocab": len(vocab) if vocab is not None else None,
        },
    )


def evaluate():
    if not CHECKPOINT.is_file():
        raise SystemExit(f"Нет весов {CHECKPOINT}")
    blob = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    rows = _read_rows()
    _train_rows, _val_rows, test_rows = _split_rows(rows)
    device, name = _device()
    batch_size = 16 if device.type == "cuda" else 4
    vocab = blob["vocab"]
    model = StaffCRNN(len(vocab) + 1).to(device)
    model.load_state_dict(blob.get("best_model") or blob["model"])
    with torch.inference_mode():
        _loss, ser, ned, seen, skipped, by_corpus = run_epoch(model, test_rows, vocab, None, device, batch_size)
    test = {
        "ser": ser,
        "omr_ned": ned,
        "staves": seen,
        "skipped": skipped,
        "device": name,
        "by_corpus": by_corpus,
    }
    metrics = json.loads(METRICS.read_text(encoding="utf-8")) if METRICS.is_file() else {}
    metrics.update(
        {
            "epoch": blob.get("epoch"),
            "epochs_planned": EPOCHS,
            "mini": MINI,
            "best_val_ser": blob.get("best_val_ser"),
            "best_val_ned": blob.get("best_val_ned"),
            "history": blob.get("history", metrics.get("history", [])),
            "test": test,
            "checkpoint": str(CHECKPOINT),
            "vocab": len(vocab),
        }
    )
    _atomic_json(METRICS, metrics)
    print(f"Отложенный тест, станов {seen}, пропуск {skipped}: SER {ser:.1%}, OMR-NED {ned:.1%}", flush=True)
    for corpus, item in by_corpus.items():
        print(f"  {corpus}: SER {item['ser']:.1%}, станов {item['staves']}", flush=True)
    return metrics


def main():
    import sys

    command = sys.argv[1] if len(sys.argv) > 1 else "train"
    if command == "train":
        train()
    elif command == "eval":
        evaluate()
    else:
        raise SystemExit("команда: train или eval")


if __name__ == "__main__":
    main()
