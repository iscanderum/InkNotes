"""Дообучение чтения стана на рукописях этапа 4а.

Старт — веса этапа 3 (staff_crnn.pt). Новые токены дописываются в конец
словаря, старые строки головы копируются, свежие получают обычную
инициализацию. Оптимизатор при этом начинается заново: форма головы другая.

Повторный запуск продолжает staff_crnn_stage4.pt. На Colab данные лежат в
/content, на Диск пишутся только веса и метрики.
"""

import json
import os
import platform
import random
import subprocess
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageOps

SEED = 42
HEIGHT = 64
HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("INKNOTES_STAGE4_DATA", HERE / "data" / "raw" / "stage4" / "prepared"))
OUT = Path(os.environ.get("INKNOTES_STAGE4_OUT", HERE / "checkpoints"))
MINI = os.environ.get("INKNOTES_MINI") == "1"
CHECKPOINT = OUT / ("staff_crnn_stage4_mini.pt" if MINI else "staff_crnn_stage4.pt")
METRICS = OUT / ("metrics_stage4_mini.json" if MINI else "metrics_stage4.json")
ANNOTATION_POLICY = "monophonic-ctc-v1"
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


def load_ink(path):
    """Чернила около 1. Полярность решается по рамке исходного кадра, до ресайза."""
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


def _read_rows():
    path = DATA / "samples.jsonl"
    if not path.is_file():
        raise SystemExit(f"Нет {path}. Сначала: python stage4_convert.py prepare")
    rows = []
    excluded = 0
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise SystemExit(f"{path}:{line_no}: некорректный JSON: {exc.msg}") from exc
        fields = ("id", "image", "corpus", "document", "split")
        if not isinstance(row, dict) or any(
            not isinstance(row.get(key), str) or not row[key].strip() for key in fields
        ):
            raise SystemExit(f"{path}:{line_no}: отсутствуют обязательные поля образца.")
        tokens = row.get("tokens")
        if not isinstance(tokens, list) or not tokens or any(
            not isinstance(token, str) or not token.strip() for token in tokens
        ):
            raise SystemExit(f"{path}:{line_no}: {row['id']}: нужен непустой список токенов.")
        if row["split"] not in ("train", "val", "test"):
            raise SystemExit(f"{path}:{line_no}: {row['id']}: неизвестная выборка {row['split']!r}.")
        image = (path.parent / row["image"]).resolve()
        if not image.is_file():
            raise SystemExit(f"{path}:{line_no}: {row['id']}: нет картинки {image}.")
        if any(token.startswith("voice.") for token in tokens):
            excluded += 1
            continue
        row["image"] = image
        rows.append(row)
    if excluded:
        print(f"Исключено многоголосных станов с разметкой по голосам: {excluded}.", flush=True)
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


def decode(logits, lengths):
    rows = []
    for row, length in zip(logits.argmax(dim=-1).tolist(), lengths):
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


def run_epoch(model, rows, vocab, optimizer, device, batch_size):
    train = optimizer is not None
    model.train(train)
    ids = {token: index + 1 for index, token in enumerate(vocab)}
    order = rows[:]
    if train:
        random.shuffle(order)
    criterion = nn.CTCLoss(blank=0)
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
            if train and any(token not in ids for token in row["tokens"]):
                raise SystemExit(f"Разметка учебного стана {row['id']} содержит токен вне словаря.")
            seq = [ids[token] for token in row["tokens"] if token in ids]
            image = _load_rows_image(row)
            if train and _conv_length(image.shape[-1]) < ctc_steps(seq):
                skipped += 1
                continue
            items.append((image, seq))
            raw.append(row["tokens"])
            chunk_corpora.append(row.get("corpus", ""))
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
            total += float(loss.detach())
            steps += 1
            if steps == 1 or steps % 10 == 0:
                print(f"  шаг {steps}, loss {float(loss.detach()):.3f}", flush=True)
        if not train and not torch.isfinite(logits).all().item():
            raise SystemExit("Модель вернула NaN или бесконечность при оценке.")
        with torch.inference_mode():
            pred = decode(logits.detach().cpu(), lengths.tolist())
        for guess, gold, corpus in zip(pred, raw, chunk_corpora):
            guessed.append([vocab[index - 1] for index in guess if 0 < index <= len(vocab)])
            truth.append(gold)
            corpora.append(corpus)
    if not truth:
        raise SystemExit(f"Не обработано ни одного стана. Пропущено: {skipped}.")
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


def _provenance():
    versions = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "pillow": getattr(Image, "__version__", None),
    }
    try:
        git = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=HERE, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError, OSError):
        git = None
    return {"seed": SEED, "versions": versions, "git": git}


def _device():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        return device, torch.cuda.get_device_name(0)
    return device, "процессор"


def _leak_check(*splits):
    documents = {}
    images = {}
    for rows in splits:
        for row in rows:
            key = row["corpus"], row["document"]
            split = row["split"]
            previous = documents.setdefault(key, split)
            if previous != split:
                raise SystemExit(f"Документ {key} находится и в {previous}, и в {split}.")
            previous = images.setdefault(row["image"], split)
            if previous != split:
                raise SystemExit(f"Изображение {row['image']} находится и в {previous}, и в {split}.")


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
    _leak_check(train_rows, val_rows, test_rows)
    if not train_rows or not val_rows or not test_rows:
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
    resume_blob = None
    if CHECKPOINT.is_file():
        blob = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
        resume_blob = blob
        if blob.get("mini", False) != MINI:
            raise SystemExit("Режим сохранённых весов отличается от текущего.")
        if blob.get("annotation_policy") != ANNOTATION_POLICY:
            raise SystemExit(
                "Эти веса этапа 4а получены до проверки разметки. "
                "Для нового обучения укажите отдельную папку INKNOTES_STAGE4_OUT."
            )
        vocab = _vocab_from(train_rows, blob.get("vocab"))
        if vocab == blob.get("vocab"):
            model = StaffCRNN(len(vocab) + 1)
            model.load_state_dict(blob["model"])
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
    came_from_stage3 = _stage3_path() is not None or CHECKPOINT.is_file()
    lr = 1e-4 if came_from_stage3 else 1e-3
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, EPOCHS))
    if resume_blob is not None:
        blob = resume_blob
        saved_scheduler = blob.get("scheduler") or {}
        if blob.get("optimizer") and saved_scheduler.get("T_max") == EPOCHS:
            try:
                optimizer.load_state_dict(blob["optimizer"])
                scheduler.load_state_dict(saved_scheduler)
                print("AdamW и расписание шага восстановлены из весов.", flush=True)
            except (ValueError, RuntimeError, KeyError) as exc:
                print(f"Состояние AdamW не подошло ({exc.__class__.__name__}). Шаг начинается заново.", flush=True)
        elif blob.get("optimizer") or saved_scheduler:
            planned = saved_scheduler.get("T_max")
            if planned not in (None, EPOCHS):
                print(
                    f"Расписание в весах рассчитано на {planned} эпох, сейчас {EPOCHS}. Шаг начинается заново.",
                    flush=True,
                )
            else:
                print("В файле весов нет пары AdamW и расписания. Шаг начинается заново.", flush=True)
        else:
            print("В файле весов нет состояния AdamW. Шаг и расписание начинаются заново.", flush=True)
    print(f"шаг обучения {lr}, AdamW, косинус на {EPOCHS} эпох", flush=True)
    if done >= EPOCHS:
        print(f"уже сделано {done} из {EPOCHS}", flush=True)
        evaluate()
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
        scheduler.step()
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
                "scheduler": scheduler.state_dict(),
                "provenance": _provenance(),
                "epoch": epoch,
                "best_val_ser": best,
                "best_val_ned": best_ned,
                "vocab": vocab,
                "history": history,
                "mini": MINI,
                "device": name,
                "stage": 4,
                "annotation_policy": ANNOTATION_POLICY,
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
            "device": _device()[0].type,
            "provenance": _provenance(),
        },
    )


def evaluate():
    if not CHECKPOINT.is_file():
        raise SystemExit(f"Нет весов {CHECKPOINT}")
    blob = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    rows = _read_rows()
    train_rows, val_rows, test_rows = _split_rows(rows)
    _leak_check(train_rows, val_rows, test_rows)
    device, name = _device()
    batch_size = 16 if device.type == "cuda" else 4
    if blob.get("mini", False) != MINI:
        raise SystemExit("Режим сохранённых весов отличается от текущего.")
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
            "device": name,
            "provenance": blob.get("provenance") or _provenance(),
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
