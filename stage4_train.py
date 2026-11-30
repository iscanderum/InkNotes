"""Дообучение чтения стана на рукописях этапа 4а.

Старт — лучшие веса этапа 3 (checkpoints/staff_crnn.pt), если рядом ещё нет
чекпоинта этапа 4а. Новые токены дописываются в конец словаря. Повторный запуск
продолжает самый поздний staff_crnn_stage4.pt или staff_crnn_stage4_step.pt:
модель, AdamW, расписание, эпоха, шаг и генераторы случайных чисел.

Картинки один раз приводятся к тензору и кладутся в кэш. Шаг читает кэш
через DataLoader. На CUDA включён autocast fp16, CTC считается в fp32.
"""

import json
import os
import pickle
import platform
import random
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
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
_STEM = os.environ.get("INKNOTES_STEM") or ("staff_crnn_stage4_mini" if MINI else "staff_crnn_stage4")
CHECKPOINT = OUT / f"{_STEM}.pt"
BEST_PATH = OUT / f"{_STEM}_best.pt"
STEP_PATH = OUT / f"{_STEM}_step.pt"
METRICS = OUT / ("metrics_stage4_mini.json" if MINI else "metrics_stage4.json")
METRICS_PUBLIC = OUT / ("metrics_mini.json" if MINI else "metrics.json")
ANNOTATION_POLICY = "monophonic-ctc-v1"
EPOCHS = int(os.environ.get("INKNOTES_EPOCHS", "1" if MINI else "12"))
SAVE_EVERY = int(os.environ.get("INKNOTES_SAVE_EVERY", "100"))
# Обрезка первого стана Berceuse, такты 1–4, после поворота страницы f3.
BERCEUSE_CROP = (400, 1160, 4680, 1385)
BERCEUSE_GOLD = [
    "clef.G-L2",
    "key.fifths.-6",
    "accidental.flat-L3",
    "accidental.flat-S4",
    "accidental.flat-S2",
    "accidental.flat-L4",
    "accidental.flat-L2",
    "accidental.flat-S3",
    "digit.2-L4",
    "digit.2-L2",
    "rest.whole-L4",
    "barline-L1",
    "rest.whole-L4",
    "barline-L1",
    "rest.whole-L4",
    "barline-L1",
    "rest.whole-L4",
    "barline-L1",
]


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


def _install_log():
    path = os.environ.get("INKNOTES_LOG")
    if not path or getattr(sys.stdout, "_inknotes_tee", False):
        return
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    handle = dest.open("a", encoding="utf-8", buffering=1)
    lock = threading.Lock()

    class _Tee:
        _inknotes_tee = True

        def write(self, data):
            with lock:
                sys.__stdout__.write(data)
                sys.__stdout__.flush()
                handle.write(data)
                handle.flush()

        def flush(self):
            with lock:
                sys.__stdout__.flush()
                handle.flush()

    sys.stdout = _Tee()
    sys.stderr = _Tee()


def _heartbeat(payload):
    dest = Path(os.environ.get("INKNOTES_HEARTBEAT", str(OUT / "progress.json")))
    body = dict(payload)
    body["timestamp"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    body["pid"] = os.getpid()
    _atomic_json(dest, body)


class _Watchdog:
    def __init__(self):
        self.epoch = 0
        self.step = 0
        self.phase = "start"
        self.beat_at = time.monotonic()
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._loop, name="inknotes-watchdog", daemon=True)

    def start(self):
        self.thread.start()

    def mark(self, epoch, step, phase):
        self.epoch = epoch
        self.step = step
        self.phase = phase
        self.beat_at = time.monotonic()

    def close(self):
        self.stop.set()

    def _loop(self):
        while not self.stop.wait(30):
            idle = time.monotonic() - self.beat_at
            if idle >= 90:
                print(
                    f"  watchdog: {self.phase} эпоха {self.epoch} шаг {self.step}, "
                    f"нет нового шага уже {idle:.0f} с",
                    flush=True,
                )


def _device():
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        props = torch.cuda.get_device_properties(0)
        name = torch.cuda.get_device_name(0)
        gb = props.total_memory / 1024**3
        print(f"Устройство: cuda, {name}, {gb:.1f} ГБ", flush=True)
        return torch.device("cuda"), f"{name} ({gb:.1f} ГБ)"
    if os.environ.get("INKNOTES_REQUIRE_CUDA") == "1" or (
        os.environ.get("INKNOTES_ALLOW_CPU") != "1" and not MINI
    ):
        raise SystemExit(
            "Нет CUDA. На Colab включите T4 и выполните Run all снова. "
            "На Windows нужен драйвер новее 2021 года и сборка PyTorch cu124, не CPU."
        )
    print("Устройство: процессор (cpu). Это не прогон на видеокарте.", flush=True)
    return torch.device("cpu"), "процессор"


def _capacity(device):
    """Пачка под объём памяти. 4 ГБ — микропачка 4 и накопление градиента."""
    if MINI or device.type != "cuda":
        batch, accum, budget = 4, 1, 10**9
    else:
        gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
        if gb < 6:
            batch, accum, budget = 4, 4, 8192
        elif gb < 12:
            batch, accum, budget = 8, 2, 16384
        else:
            batch, accum, budget = 32, 1, 49152
    if os.environ.get("INKNOTES_BATCH"):
        batch = max(1, int(os.environ["INKNOTES_BATCH"]))
    if os.environ.get("INKNOTES_ACCUM"):
        accum = max(1, int(os.environ["INKNOTES_ACCUM"]))
    if os.environ.get("INKNOTES_WIDTH_BUDGET"):
        budget = max(1, int(os.environ["INKNOTES_WIDTH_BUDGET"]))
    return batch, accum, budget


def _workers(device):
    if os.environ.get("INKNOTES_WORKERS"):
        return max(0, int(os.environ["INKNOTES_WORKERS"]))
    if device.type != "cuda" or MINI:
        return 0
    cpus = os.cpu_count() or 2
    gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
    if gb < 6:
        return min(4, max(2, cpus // 4))
    return min(2, max(1, cpus))


def _cache_dir():
    env = os.environ.get("INKNOTES_TENSOR_CACHE")
    if env:
        return Path(env)
    return DATA / "tensor-cache"


def _cache_key(sample_id):
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in sample_id)
    return safe[:120]


def cache_rows(rows):
    """Один раз привести стан к тензору. Повторный запуск берёт готовые файлы."""
    cache = _cache_dir()
    cache.mkdir(parents=True, exist_ok=True)
    manifest_path = cache / "manifest.json"
    manifest = {}
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    built = reused = 0
    total = len(rows)
    for index, row in enumerate(rows, start=1):
        key = _cache_key(row["id"])
        path = cache / f"{key}.pt"
        if path.is_file() and row["id"] in manifest:
            reused += 1
        else:
            ink = load_ink(row["image"]).half()
            _atomic_torch(path, {"ink": ink, "width": int(ink.shape[-1])})
            manifest[row["id"]] = int(ink.shape[-1])
            built += 1
        if index == 1 or index % 200 == 0 or index == total:
            print(f"  кэш станов {index}/{total}, новых {built}, готовых {reused}", flush=True)
            _heartbeat({"phase": "cache", "step": index, "total": total, "built": built, "loss": None, "epoch": 0})
    _atomic_json(manifest_path, manifest)
    print(f"Кэш: {cache}, новых {built}, из кэша {reused}", flush=True)
    return manifest


def _spread(rows, limit):
    if limit <= 0 or len(rows) <= limit:
        return rows
    step = len(rows) / limit
    return [rows[int(i * step)] for i in range(limit)]


class StaffDataset(torch.utils.data.Dataset):
    def __init__(self, rows, cache):
        self.rows = rows
        self.cache = str(cache)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        path = Path(self.cache) / f"{_cache_key(row['id'])}.pt"
        blob = torch.load(path, map_location="cpu", weights_only=True)
        return blob["ink"].float(), row["seq"], row["tokens"], row["corpus"]


class _BatchSampler(torch.utils.data.Sampler):
    def __init__(self, batches, shuffle, seed, skip):
        self.batches = batches
        self.shuffle = shuffle
        self.seed = seed
        self.skip = skip

    def __iter__(self):
        order = list(self.batches)
        if self.shuffle:
            random.Random(self.seed).shuffle(order)
        return iter(order[self.skip :])

    def __len__(self):
        return max(0, len(self.batches) - self.skip)


def _width_batches(rows, batch_size, budget):
    order = sorted(range(len(rows)), key=lambda i: (rows[i]["width"], i))
    batches = []
    current = []
    total = 0
    for index in order:
        width = rows[index]["width"]
        if current and (len(current) >= batch_size or total + width > budget):
            batches.append(current)
            current = []
            total = 0
        current.append(index)
        total += width
    if current:
        batches.append(current)
    return batches


def collate_batch(items):
    width = max(image.shape[-1] for image, _seq, _tokens, _corpus in items)
    images = torch.zeros(len(items), 1, HEIGHT, width)
    lengths = []
    targets = []
    target_lengths = []
    gold = []
    corpora = []
    for row_index, (image, seq, tokens, corpus) in enumerate(items):
        images[row_index, :, :, : image.shape[-1]] = image
        lengths.append(_conv_length(int(image.shape[-1])))
        targets.extend(seq)
        target_lengths.append(len(seq))
        gold.append(tokens)
        corpora.append(corpus)
    return (
        images,
        torch.tensor(lengths),
        torch.tensor(targets, dtype=torch.long),
        torch.tensor(target_lengths),
        gold,
        corpora,
    )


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


def _attach(rows, vocab, manifest, strict):
    ids = {token: index + 1 for index, token in enumerate(vocab)}
    kept = []
    skipped = 0
    for row in rows:
        if row["id"] not in manifest:
            raise SystemExit(f"В кэше нет стана {row['id']}")
        width = int(manifest[row["id"]])
        missing = [token for token in row["tokens"] if token not in ids]
        if missing and strict:
            raise SystemExit(f"Разметка учебного стана {row['id']} содержит токен вне словаря: {missing[0]}")
        seq = [ids[token] for token in row["tokens"] if token in ids]
        if not seq or (strict and _conv_length(width) < ctc_steps(seq)):
            skipped += 1
            continue
        kept.append(
            {
                "id": row["id"],
                "seq": seq,
                "tokens": list(row["tokens"]),
                "corpus": row.get("corpus", ""),
                "width": width,
            }
        )
    return kept, skipped


def _loader(rows, batch_size, budget, shuffle, seed, device, skip):
    batches = _width_batches(rows, batch_size, budget)
    sampler = _BatchSampler(batches, shuffle, seed, skip)
    workers = _workers(device)
    kwargs = {
        "pin_memory": device.type == "cuda",
    }
    if workers:
        try:
            torch.multiprocessing.set_sharing_strategy("file_system")
        except RuntimeError:
            pass
        kwargs.update(
            num_workers=workers,
            persistent_workers=True,
            prefetch_factor=2,
            multiprocessing_context="spawn",
        )
    loader = torch.utils.data.DataLoader(
        StaffDataset(rows, _cache_dir()),
        batch_sampler=sampler,
        collate_fn=collate_batch,
        **kwargs,
    )
    return loader, len(batches)


def _shutdown(loader):
    iterator = getattr(loader, "_iterator", None)
    if iterator is not None and hasattr(iterator, "_shutdown_workers"):
        try:
            iterator._shutdown_workers()
        except Exception:
            pass


def _capture_rng():
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng(state):
    if not state:
        print("В чекпоинте нет состояния генераторов. Они начинают заново.", flush=True)
        return
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state.get("cuda") and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])
    print("Генераторы случайных чисел восстановлены.", flush=True)


def _output_dirs():
    folders = []
    local = os.environ.get("INKNOTES_LOCAL_OUT")
    if local:
        folders.append(Path(local))
    if OUT not in folders:
        folders.append(OUT)
    return folders


def _store(kind, payload):
    name = {"latest": f"{_STEM}.pt", "step": f"{_STEM}_step.pt", "best": f"{_STEM}_best.pt"}[kind]
    written = []
    for folder in _output_dirs():
        path = folder / name
        print(f"пишу {kind}: {path}", flush=True)
        _atomic_torch(path, payload)
        written.append(str(path))
    return written


def _finished(blob):
    if "epoch_finished" in blob:
        return bool(blob["epoch_finished"])
    return "micro" not in blob


def _rank(blob):
    epoch = int(blob.get("epoch") or 0)
    if _finished(blob):
        return epoch, 1_000_000_000
    return epoch, int(blob.get("micro") or 0)


def _read_checkpoint(path):
    try:
        blob = torch.load(path, map_location="cpu", weights_only=False)
    except (OSError, RuntimeError, EOFError, pickle.UnpicklingError) as exc:
        print(f"не читается {path}: {exc.__class__.__name__}", flush=True)
        return None
    if not isinstance(blob, dict) or "model" not in blob and "best_model" not in blob:
        print(f"пропускаю {path}: это не чекпоинт модели", flush=True)
        return None
    if blob.get("mini", False) != MINI:
        print(f"пропускаю {path}: режим мини не совпал", flush=True)
        return None
    if blob.get("annotation_policy") not in (None, ANNOTATION_POLICY):
        print(f"пропускаю {path}: другая разметка", flush=True)
        return None
    return blob


def _latest_blob():
    found = []
    seen = set()
    for folder in _output_dirs():
        for name in (f"{_STEM}_step.pt", f"{_STEM}.pt"):
            path = folder / name
            if not path.is_file():
                continue
            key = str(path.resolve())
            if key in seen:
                continue
            seen.add(key)
            blob = _read_checkpoint(path)
            if blob is not None:
                found.append((path, blob))
    if not found:
        return None, None
    path, blob = max(found, key=lambda item: _rank(item[1]))
    print(f"последний чекпоинт: {path}, эпоха {blob.get('epoch')}, микрошаг {blob.get('micro', 0)}", flush=True)
    return path, blob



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
    return _train_v2()



def _use_amp(device):
    return device.type == "cuda" and os.environ.get("INKNOTES_AMP", "1") != "0"


def _hold_bn(model):
    """Batch-norm stats from stage 3 stay put. A microbatch of 4 was rewriting them."""
    if os.environ.get("INKNOTES_FREEZE_BN") != "1":
        return model
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.eval()
            for param in module.parameters():
                param.requires_grad_(False)
    return model


def _payload(model, optimizer, scheduler, scaler, epoch, micro, finished, best, best_ned, best_state, vocab, history, device_name):
    state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    if best_state is None:
        best_state = state
    return {
        "model": state,
        "best_model": best_state,
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "scaler": scaler.state_dict() if scaler is not None and scaler.is_enabled() else None,
        "rng": _capture_rng(),
        "provenance": _provenance(),
        "epoch": epoch,
        "micro": micro,
        "epoch_finished": finished,
        "best_val_ser": best,
        "best_val_ned": best_ned,
        "vocab": vocab,
        "history": history,
        "mini": MINI,
        "device": device_name,
        "stage": 4,
        "annotation_policy": ANNOTATION_POLICY,
    }


def _best_payload(best_state, vocab, epoch, best, best_ned, device_name):
    return {
        "kind": "best",
        "best_model": best_state,
        "vocab": vocab,
        "epoch": epoch,
        "best_val_ser": best,
        "best_val_ned": best_ned,
        "mini": MINI,
        "device": device_name,
        "stage": 4,
        "annotation_policy": ANNOTATION_POLICY,
        "provenance": _provenance(),
    }


def _prepare_model(train_rows, device):
    done_epoch = 0
    start_micro = 0
    best = 1.1
    best_ned = 1.1
    best_state = None
    history = []
    resume = None
    _path, blob = _latest_blob()
    if blob is not None and "model" in blob:
        resume = blob
        vocab = _vocab_from(train_rows, blob.get("vocab"))
        if vocab == list(blob.get("vocab") or []):
            model = StaffCRNN(len(vocab) + 1)
            model.load_state_dict(blob["model"])
            if _finished(blob):
                done_epoch = int(blob.get("epoch") or 0)
                start_micro = 0
            else:
                done_epoch = int(blob.get("epoch") or 1) - 1
                start_micro = int(blob.get("micro") or 0)
            best = float(blob.get("best_val_ser", 1.1))
            best_ned = float(blob.get("best_val_ned", 1.1))
            best_state = blob.get("best_model")
            history = list(blob.get("history") or [])
            print(
                f"продолжаю этап 4а: закончено эпох {done_epoch}, микрошаг {start_micro}, "
                f"лучшая проверка SER {best:.1%}",
                flush=True,
            )
        else:
            model = _grow(blob["model"], blob["vocab"], vocab)
            print(f"словарь этапа 4а вырос с {len(blob['vocab'])} до {len(vocab)}", flush=True)
    else:
        stage3 = _stage3_path()
        if stage3 is not None:
            loaded = torch.load(stage3, map_location="cpu", weights_only=False)
            old_vocab = list(loaded["vocab"])
            vocab = _vocab_from(train_rows, old_vocab)
            model = _grow(loaded.get("best_model") or loaded["model"], old_vocab, vocab)
            ser = loaded.get("val_ser")
            ser_text = f"{ser:.1%}" if isinstance(ser, float) else "не записана"
            print(f"старт с этапа 3: {stage3}", flush=True)
            print(
                f"В файле нет номера эпохи. Это лучшие веса проверки, SER {ser_text}. "
                f"Словарь {len(old_vocab)} → {len(vocab)}.",
                flush=True,
            )
        else:
            vocab = _vocab_from(train_rows, [])
            model = StaffCRNN(len(vocab) + 1)
            print(f"весов этапа 3 нет рядом, учусь с нуля, словарь {len(vocab)}", flush=True)
    model = model.to(device)
    _hold_bn(model)
    came = resume is not None or _stage3_path() is not None
    if os.environ.get("INKNOTES_LR"):
        lr = float(os.environ["INKNOTES_LR"])
    else:
        lr = 1e-4 if came else 1e-3
    trainable = [param for param in model.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-4)
    print(f"шаг обучения {lr:g}, batch-norm заморожен {os.environ.get('INKNOTES_FREEZE_BN') == '1'}", flush=True)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, EPOCHS))
    scaler = torch.amp.GradScaler("cuda", enabled=_use_amp(device))
    if resume is not None and resume.get("optimizer") and (resume.get("scheduler") or {}).get("T_max") == EPOCHS:
        try:
            optimizer.load_state_dict(resume["optimizer"])
            scheduler.load_state_dict(resume["scheduler"])
            if resume.get("scaler") and scaler.is_enabled():
                scaler.load_state_dict(resume["scaler"])
            print("AdamW, расписание и scaler восстановлены.", flush=True)
        except (ValueError, RuntimeError, KeyError) as exc:
            print(f"Состояние AdamW не подошло ({exc.__class__.__name__}). Шаг начинается заново.", flush=True)
    elif resume is not None:
        print("Расписание в чекпоинте не совпало с числом эпох. Шаг начинается заново.", flush=True)
    if resume is not None:
        _restore_rng(resume.get("rng"))
    return {
        "model": model,
        "vocab": vocab,
        "optimizer": optimizer,
        "scheduler": scheduler,
        "scaler": scaler,
        "done_epoch": done_epoch,
        "start_micro": start_micro,
        "best": best,
        "best_ned": best_ned,
        "best_state": best_state,
        "history": history,
        "lr": lr,
    }


def _scores(guessed, truth, corpora, vocab):
    readable = []
    for guess in guessed:
        readable.append([vocab[index - 1] for index in guess if 0 < index <= len(vocab)])
    ser, ned = sequence_scores(readable, truth)
    by_corpus = {}
    for corpus in sorted(set(corpora)):
        pairs = [(pred, gold) for pred, gold, name in zip(readable, truth, corpora) if name == corpus]
        if pairs:
            by_corpus[corpus] = {
                "ser": sequence_scores([item[0] for item in pairs], [item[1] for item in pairs])[0],
                "staves": len(pairs),
                "n": len(pairs),
            }
    return ser, ned, by_corpus


def _clip_and_step(model, optimizer, scaler, use_amp):
    """Clip, then step. A non-finite norm must not kill the run.

    With AMP, unscale records inf before the clip. scaler.step then skips
    the update and scaler.update lowers the scale, so the next step can
    be finite. Raising here restarted the whole epoch from step 0.
    """
    if use_amp:
        scaler.unscale_(optimizer)
    grad_norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), 5.0, error_if_nonfinite=False
    )
    finite = bool(torch.isfinite(grad_norm).item())
    if use_amp:
        scaler.step(optimizer)
        scaler.update()
    elif finite:
        optimizer.step()
    if not finite:
        note = "масштаб AMP уменьшен" if use_amp else "шаг AdamW не сделан"
        print(f"  шаг оптимизатора пропущен: норма градиента не конечна, {note}", flush=True)
    return finite


def _run_pass(
    model, rows, vocab, optimizer, scaler, device, batch_size, budget, accum,
    epoch, micro_start, device_name, watchdog, phase, bundle=None,
):
    train_mode = optimizer is not None
    model.train(train_mode)
    _hold_bn(model)
    use_amp = _use_amp(device)
    loader, n_batches = _loader(
        rows, batch_size, budget, shuffle=train_mode, seed=SEED + epoch, device=device, skip=micro_start if train_mode else 0,
    )
    criterion = nn.CTCLoss(blank=0)
    total = 0.0
    micro = micro_start if train_mode else 0
    pending = 0
    opt_steps = 0
    if train_mode:
        optimizer.zero_grad(set_to_none=True)
    guessed, truth, corpora = [], [], []
    last_heartbeat = time.monotonic()
    watchdog.mark(epoch, micro, phase)
    try:
        for batch in loader:
            started = time.perf_counter()
            images, lengths, targets, target_lengths, gold, chunk_corpora = batch
            images = images.to(device, non_blocking=device.type == "cuda")
            try:
                context = torch.inference_mode() if not train_mode else torch.enable_grad()
                with context:
                    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                        logits = model(images, lengths)
                if train_mode:
                    log_probs = torch.log_softmax(logits.float(), dim=-1).permute(1, 0, 2)
                    loss = criterion(log_probs, targets.to(device), lengths, target_lengths)
                    if not torch.isfinite(loss).item():
                        raise SystemExit("CTC вернула NaN или бесконечность. Веса этого шага не обновлены.")
                    backward = loss / accum
                    if use_amp:
                        scaler.scale(backward).backward()
                    else:
                        backward.backward()
                    pending += 1
                    micro += 1
                    took = time.perf_counter() - started
                    print(
                        f"  шаг {micro}/{n_batches} эпоха {epoch} loss {float(loss.detach()):.3f} {took:.2f}с",
                        flush=True,
                    )
                    if took > 60:
                        print(f"  предупреждение: шаг {micro} занял {took:.0f} с", flush=True)
                    total += float(loss.detach())
                    if pending == accum:
                        _clip_and_step(model, optimizer, scaler, use_amp)
                        optimizer.zero_grad(set_to_none=True)
                        pending = 0
                        opt_steps += 1
                        if bundle is not None and SAVE_EVERY > 0 and micro % SAVE_EVERY == 0:
                            _save_step(bundle, device_name, epoch, micro)
                else:
                    if not torch.isfinite(logits).all().item():
                        raise SystemExit("Модель вернула NaN или бесконечность при оценке.")
                    micro += 1
                    if micro == 1 or micro % 20 == 0 or micro == n_batches:
                        print(f"  {phase} шаг {micro}/{n_batches}", flush=True)
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower():
                    torch.cuda.empty_cache()
                    raise SystemExit(
                        "Не хватило памяти видеокарты на этом стане. "
                        "Уменьшите INKNOTES_BATCH или INKNOTES_WIDTH_BUDGET и запустите снова: "
                        "чекпоинт продолжит обучение."
                    ) from exc
                raise
            with torch.inference_mode():
                pred = decode(logits.detach().float().cpu(), lengths.tolist())
            guessed.extend(pred)
            truth.extend(gold)
            corpora.extend(chunk_corpora)
            watchdog.mark(epoch, micro, phase)
            now = time.monotonic()
            if now - last_heartbeat >= 120:
                last_loss = float(loss.detach()) if train_mode else None
                _heartbeat(
                    {
                        "phase": phase,
                        "epoch": epoch,
                        "step": micro,
                        "steps": n_batches,
                        "loss": last_loss,
                        "device": device_name,
                    }
                )
                last_heartbeat = now
    finally:
        _shutdown(loader)
    if train_mode and pending:
        _clip_and_step(model, optimizer, scaler, use_amp)
        optimizer.zero_grad(set_to_none=True)
    if not truth:
        raise SystemExit(f"Не обработано ни одного стана на фазе {phase}.")
    ser, ned, by_corpus = _scores(guessed, truth, corpora, vocab)
    loss_mean = total / max(1, micro - micro_start) if train_mode else 0.0
    return loss_mean, ser, ned, len(truth), by_corpus, micro, opt_steps


def _save_step(bundle, device_name, epoch, micro, save_best=False):
    payload = _payload(
        bundle["model"], bundle["optimizer"], bundle["scheduler"], bundle["scaler"],
        epoch, micro, False, bundle["best"], bundle["best_ned"], bundle["best_state"],
        bundle["vocab"], bundle["history"], device_name,
    )
    _store("step", payload)
    if save_best and bundle["best_state"] is not None:
        _store("best", _best_payload(bundle["best_state"], bundle["vocab"], epoch, bundle["best"], bundle["best_ned"], device_name))


def _primus_val(model, vocab, device):
    """Same PrIMuS validation staves as stage 3. Does not write stage-3 weights."""
    import staff_reader

    index_path = staff_reader.STAFF_DIR / "index.json"
    if not index_path.is_file():
        print("PrIMuS проверка пропущена: нет индекса", flush=True)
        return None
    index = json.loads(index_path.read_text(encoding="utf-8"))
    _loss, ser, ned, seen, skipped = staff_reader.run_epoch(
        model, index["val"], vocab, None, device, 8
    )
    print(
        f"PrIMuS проверка SER {ser:.1%} OMR-NED {ned:.1%} ({seen}, пропуск {skipped})",
        flush=True,
    )
    return {"ser": ser, "ned": ned, "n": seen, "skipped": skipped}


def _train_v2():
    _install_log()
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    device, device_name = _device()
    torch.set_num_threads(2 if device.type == "cuda" else min(4, os.cpu_count() or 1))
    batch_size, accum, budget = _capacity(device)
    use_amp = _use_amp(device)
    print(
        f"Пачка до {batch_size}, накопление градиента {accum}, бюджет ширины {budget}, "
        f"AMP {use_amp}, воркеры {_workers(device)}, эпох {EPOCHS}, мини {MINI}",
        flush=True,
    )
    if "retry" in _STEM:
        print("стадия: 4a повтор", flush=True)
    rows = _read_rows()
    train_rows, val_rows, test_rows = _split_rows(rows)
    _leak_check(train_rows, val_rows, test_rows)
    if not train_rows or not val_rows or not test_rows:
        raise SystemExit(f"пустая выборка: учёба {len(train_rows)}, проверка {len(val_rows)}, тест {len(test_rows)}")
    manifest = cache_rows(train_rows + val_rows + test_rows)
    bundle = _prepare_model(train_rows, device)
    train_kept, train_skipped = _attach(train_rows, bundle["vocab"], manifest, strict=True)
    val_kept, val_skipped = _attach(val_rows, bundle["vocab"], manifest, strict=False)
    print(
        f"станов: учёба {len(train_kept)} (пропуск {train_skipped}), "
        f"проверка {len(val_kept)} (пропуск {val_skipped}), тест {len(test_rows)}",
        flush=True,
    )
    if bundle["done_epoch"] >= EPOCHS and bundle["start_micro"] == 0:
        print(f"уже сделано {bundle['done_epoch']} из {EPOCHS}", flush=True)
        evaluate()
        return
    watchdog = _Watchdog()
    watchdog.start()
    stall = 0
    last_epoch = bundle["done_epoch"]
    try:
        start_epoch = bundle["done_epoch"] + 1
        for epoch in range(start_epoch, EPOCHS + 1):
            micro_start = bundle["start_micro"] if epoch == start_epoch else 0
            _heartbeat({"phase": "train", "epoch": epoch, "step": micro_start, "loss": None, "device": device_name})
            loss, ser, ned, seen, _by, micro, opt_steps = _run_pass(
                bundle["model"], train_kept, bundle["vocab"], bundle["optimizer"], bundle["scaler"],
                device, batch_size, budget, accum, epoch, micro_start, device_name, watchdog, "учёба",
                bundle,
            )
            _loss, val_ser, val_ned, val_seen, _val_by, _m, _o = _run_pass(
                bundle["model"], val_kept, bundle["vocab"], None, bundle["scaler"],
                device, batch_size, budget, accum, epoch, 0, device_name, watchdog, "проверка",
            )
            bundle["history"].append(
                {
                    "epoch": epoch,
                    "loss": loss,
                    "train_ser": ser,
                    "train_ned": ned,
                    "val_ser": val_ser,
                    "val_ned": val_ned,
                    "optimizer_steps": opt_steps,
                }
            )
            print(
                f"эпоха {epoch}/{EPOCHS}  loss {loss:.3f}  учёба SER {ser:.1%} OMR-NED {ned:.1%} "
                f"({seen}, пропуск {train_skipped})  проверка SER {val_ser:.1%} OMR-NED {val_ned:.1%} "
                f"({val_seen}, пропуск {val_skipped})",
                flush=True,
            )
            primus = _primus_val(bundle["model"], bundle["vocab"], device) if "retry" in _STEM else None
            if primus is not None:
                bundle["history"][-1]["primus_val_ser"] = primus["ser"]
                bundle["history"][-1]["primus_val_n"] = primus["n"]
                bundle["history"][-1]["primus_val_skipped"] = primus["skipped"]
            bundle["scheduler"].step()
            state = {key: value.detach().cpu().clone() for key, value in bundle["model"].state_dict().items()}
            improved = val_ser < bundle["best"]
            if improved:
                bundle["best"] = val_ser
                bundle["best_ned"] = val_ned
                bundle["best_state"] = state
                stall = 0
                _store(
                    "best",
                    _best_payload(state, bundle["vocab"], epoch, bundle["best"], bundle["best_ned"], device_name),
                )
            elif "retry" in _STEM:
                stall += 1
            finished = _payload(
                bundle["model"], bundle["optimizer"], bundle["scheduler"], bundle["scaler"],
                epoch, micro, True, bundle["best"], bundle["best_ned"], bundle["best_state"],
                bundle["vocab"], bundle["history"], device_name,
            )
            _store("latest", finished)
            _write_metrics(epoch, bundle["best"], bundle["best_ned"], bundle["history"], None, bundle["vocab"], device_name)
            bundle["start_micro"] = 0
            if SAVE_EVERY and opt_steps:
                pass
            _save_step(bundle, device_name, epoch, micro)
            last_epoch = epoch
            if "retry" in _STEM and stall >= 3:
                print(
                    f"4a повтор: проверка не улучшалась 3 эпохи, останавливаюсь на эпохе {epoch}. "
                    f"Лучшая проверка SER {bundle['best']:.1%}",
                    flush=True,
                )
                break
    finally:
        watchdog.close()
    if "retry" in _STEM:
        print(
            f"4a повтор завершён, эпох {last_epoch}, лучшая проверка SER {bundle['best']:.1%}",
            flush=True,
        )
    else:
        print(f"обучение дошло до эпохи {EPOCHS}, лучшая проверка SER {bundle['best']:.1%}", flush=True)
    evaluate()


def _write_metrics(epoch, best, best_ned, history, test, vocab, device_name=None, berceuse=None):
    body = {
        "epoch": epoch,
        "epochs_planned": EPOCHS,
        "mini": MINI,
        "best_val_ser": best,
        "best_val_ned": best_ned,
        "history": history,
        "test": test,
        "berceuse": berceuse,
        "checkpoint": str(CHECKPOINT),
        "best_checkpoint": str(BEST_PATH),
        "vocab": len(vocab) if vocab is not None else None,
        "device": device_name or (_device()[1] if torch.cuda.is_available() or MINI or os.environ.get("INKNOTES_ALLOW_CPU") == "1" else None),
        "provenance": _provenance(),
    }
    _atomic_json(METRICS, body)
    _atomic_json(METRICS_PUBLIC, body)


def _load_eval_model(device):
    path = BEST_PATH if BEST_PATH.is_file() else CHECKPOINT
    if not path.is_file():
        for folder in _output_dirs():
            for name in (f"{_STEM}_best.pt", f"{_STEM}.pt"):
                candidate = folder / name
                if candidate.is_file():
                    path = candidate
                    break
    if not path.is_file():
        raise SystemExit(f"Нет весов {CHECKPOINT}")
    blob = _read_checkpoint(path)
    if blob is None:
        raise SystemExit(f"Не читается {path}")
    vocab = blob["vocab"]
    state = blob.get("best_model") or blob.get("model")
    model = StaffCRNN(len(vocab) + 1).to(device)
    model.load_state_dict(state)
    model.eval()
    print(f"оценка по весам {path}", flush=True)
    return model, vocab, blob, path


def _align(hyp, gold):
    n, m = len(hyp), len(gold)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    back = [[None] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i
        back[i][0] = "add"
    for j in range(1, m + 1):
        dp[0][j] = j
        back[0][j] = "miss"
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            sub = dp[i - 1][j - 1] + (0 if hyp[i - 1] == gold[j - 1] else 1)
            delete = dp[i - 1][j] + 1
            insert = dp[i][j - 1] + 1
            best = min(sub, delete, insert)
            dp[i][j] = best
            if best == sub:
                back[i][j] = "eq" if hyp[i - 1] == gold[j - 1] else "sub"
            elif best == delete:
                back[i][j] = "add"
            else:
                back[i][j] = "miss"
    ops = []
    i, j = n, m
    while i or j:
        op = back[i][j]
        if op in ("eq", "sub"):
            ops.append((op, hyp[i - 1], gold[j - 1]))
            i, j = i - 1, j - 1
        elif op == "add":
            ops.append(("add", hyp[i - 1], None))
            i -= 1
        else:
            ops.append(("miss", None, gold[j - 1]))
            j -= 1
    ops.reverse()
    return dp[n][m], ops


def _berceuse_gold():
    path = DATA / "samples.jsonl"
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if "debussy-system-0039-p1-s1" not in line:
                continue
            row = json.loads(line)
            if row.get("id") != "debussy-system-0039-p1-s1":
                continue
            prefix = []
            rests = 0
            for token in row["tokens"]:
                prefix.append(token)
                if token.startswith("rest."):
                    rests += 1
                if rests == 4 and token.startswith("barline"):
                    break
            if prefix != BERCEUSE_GOLD:
                raise SystemExit("Эталон Berceuse в samples.jsonl не совпал с зафиксированными 18 токенами.")
            return prefix
    return list(BERCEUSE_GOLD)


def _recognize_image(model, vocab, device, image_path):
    model.eval()
    image = load_ink(image_path)
    length = _conv_length(int(image.shape[-1]))
    use_amp = _use_amp(device)
    with torch.inference_mode():
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(image.unsqueeze(0).to(device), torch.tensor([length]))
    ids = decode(logits.float().cpu(), [length])[0]
    return [vocab[index - 1] for index in ids if 0 < index <= len(vocab)]


def berceuse(model=None, vocab=None, device=None, device_name=None):
    """Тот же кроп: folio f3, поворот, такты 1–4 первого стана. n=1."""
    from stage4_convert import extract_berceuse_page, note_facts

    page = extract_berceuse_page()
    from restoration.classical import _rotate, estimate_skew

    gray = np.asarray(Image.open(page).convert("L"))
    angle = float(estimate_skew(gray))
    rotated = _rotate(gray, angle, expand=True)
    x0, y0, x1, y1 = BERCEUSE_CROP
    if abs(rotated.shape[0] - 6523) > 4 or abs(rotated.shape[1] - 5000) > 4:
        raise SystemExit(
            f"После поворота на {angle:.2f}° размер {rotated.shape[0]}×{rotated.shape[1]}, "
            "ожидалось около 6523×5000. Обрезка стана не совпала с прошлым кропом."
        )
    if rotated.shape[0] < y1 or rotated.shape[1] < x1:
        raise SystemExit(f"Кроп {BERCEUSE_CROP} не влезает в кадр {rotated.shape}.")
    crop = rotated[y0:y1, x0:x1]
    crop_path = page.with_name("berceuse-staff-m1-4.png")
    Image.fromarray(crop).save(crop_path)
    if model is None:
        device, device_name = _device()
        model, vocab, _blob, path = _load_eval_model(device)
    else:
        path = BEST_PATH if BEST_PATH.is_file() else CHECKPOINT
    hyp = _recognize_image(model, vocab, device, crop_path)
    gold = _berceuse_gold()
    edits, ops = _align(hyp, gold)
    expanded = levenshtein(hyp, gold, 2)
    missed = [token for op, _hyp, token in ops if op == "miss"]
    added = [token for op, token, _gold in ops if op == "add"]
    substituted = [(left, right) for op, left, right in ops if op == "sub"]
    facts_gold = note_facts(gold)
    facts_hyp = note_facts(hyp)
    report = {
        "n": 1,
        "staves": 1,
        "skipped": 0,
        "ser": edits / len(gold),
        "edits": edits,
        "gold_tokens": len(gold),
        "hyp_tokens": len(hyp),
        "omr_ned": expanded / (len(hyp) + len(gold)) if hyp or gold else 0.0,
        "missed": missed,
        "added": added,
        "substituted": substituted,
        "sounding_notes_gold": len(facts_gold),
        "sounding_notes_hyp": len(facts_hyp),
        "pitch_changes": 0,
        "duration_changes": 0,
        "onset_changes": 0,
        "angle": angle,
        "crop": {"x0": x0, "y0": y0, "x1": x1, "y1": y1, "page": str(page)},
        "checkpoint": str(path),
        "device": device_name,
        "hypothesis": hyp,
    }
    print(
        f"Berceuse, n=1, пропуск 0: SER {report['ser']:.1%} ({edits}/{len(gold)}), "
        f"OMR-NED {report['omr_ned']:.1%}, угол {angle:.2f}°",
        flush=True,
    )
    print(f"  пропущено токенов {len(missed)}, лишних {len(added)}, замен {len(substituted)}", flush=True)
    print(
        f"  звучащих нот в эталоне {len(facts_gold)}, в чтении {len(facts_hyp)}. "
        "Совпавших звучащих нот нет, поэтому сдвига высоты, длительности или доли нет.",
        flush=True,
    )
    return report


def evaluate():
    _install_log()
    device, device_name = _device()
    batch_size, accum, budget = _capacity(device)
    model, vocab, blob, path = _load_eval_model(device)
    rows = _read_rows()
    train_rows, val_rows, test_rows = _split_rows(rows)
    _leak_check(train_rows, val_rows, test_rows)
    manifest = cache_rows(test_rows)
    kept, skipped = _attach(test_rows, vocab, manifest, strict=False)
    watchdog = _Watchdog()
    watchdog.start()
    try:
        _loss, ser, ned, seen, by_corpus, _micro, _opt = _run_pass(
            model, kept, vocab, None, None, device, batch_size, budget, accum,
            epoch=0, micro_start=0, device_name=device_name, watchdog=watchdog, phase="тест",
        )
    finally:
        watchdog.close()
    test = {
        "ser": ser,
        "omr_ned": ned,
        "staves": seen,
        "n": seen,
        "skipped": skipped,
        "device": device_name,
        "by_corpus": by_corpus,
        "checkpoint": str(path),
    }
    metrics = json.loads(METRICS.read_text(encoding="utf-8")) if METRICS.is_file() else {}
    metrics.update(
        {
            "epoch": blob.get("epoch"),
            "epochs_planned": EPOCHS,
            "mini": MINI,
            "best_val_ser": blob.get("best_val_ser", metrics.get("best_val_ser")),
            "best_val_ned": blob.get("best_val_ned", metrics.get("best_val_ned")),
            "history": blob.get("history", metrics.get("history", [])),
            "test": test,
            "checkpoint": str(path),
            "vocab": len(vocab),
            "device": device_name,
            "provenance": blob.get("provenance") or _provenance(),
        }
    )
    _atomic_json(METRICS, metrics)
    _atomic_json(METRICS_PUBLIC, metrics)
    print(
        f"Отложенный тест, станов {seen}, пропуск {skipped}: SER {ser:.1%}, OMR-NED {ned:.1%}",
        flush=True,
    )
    for corpus, item in by_corpus.items():
        print(f"  {corpus}: SER {item['ser']:.1%}, станов {item['staves']}", flush=True)
    if not MINI:
        report = berceuse(model, vocab, device, device_name)
        metrics["berceuse"] = report
        _atomic_json(METRICS, metrics)
        _atomic_json(METRICS_PUBLIC, metrics)
    return metrics


def benchmark():
    """Несколько шагов учёбы. Число секунд на шаг — замер, не качество модели."""
    _install_log()
    device, device_name = _device()
    batch_size, accum, budget = _capacity(device)
    rows = _read_rows()
    train_rows, _val, _test = _split_rows(rows)
    limit = os.environ.get("INKNOTES_BENCH_LIMIT")
    if limit:
        train_rows = _spread(train_rows, int(limit))
    elif device.type != "cuda":
        train_rows = _spread(train_rows, 64)
    manifest = cache_rows(train_rows)
    bundle = _prepare_model(train_rows, device)
    kept, skipped = _attach(train_rows, bundle["vocab"], manifest, strict=True)
    batches = _width_batches(kept, batch_size, budget)
    if len(batches) > 8:
        picks = [batches[int(i * (len(batches) - 1) / 7)] for i in range(8)]
    else:
        picks = batches
    model = bundle["model"]
    optimizer = bundle["optimizer"]
    scaler = bundle["scaler"]
    use_amp = _use_amp(device)
    criterion = nn.CTCLoss(blank=0)
    dataset = StaffDataset(kept, _cache_dir())
    times = []
    widths = []
    utils = []
    optimizer.zero_grad(set_to_none=True)
    for step, indexes in enumerate(picks, start=1):
        images, lengths, targets, target_lengths, _gold, _corpora = collate_batch([dataset[i] for i in indexes])
        widths.append(int(images.shape[-1]))
        images = images.to(device)
        started = time.perf_counter()
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(images, lengths)
        loss = criterion(
            torch.log_softmax(logits.float(), dim=-1).permute(1, 0, 2),
            targets.to(device),
            lengths,
            target_lengths,
        )
        if use_amp:
            scaler.scale(loss / accum).backward()
            scaler.unscale_(optimizer)
            scaler.step(optimizer)
            scaler.update()
        else:
            (loss / accum).backward()
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        if device.type == "cuda":
            torch.cuda.synchronize()
            try:
                utils.append(int(torch.cuda.utilization()))
            except Exception:
                pass
        took = time.perf_counter() - started
        times.append(took)
        print(f"  замер {step}/{len(picks)} ширина {widths[-1]} {took:.3f}с loss {float(loss.detach()):.3f}", flush=True)
    mean = sum(times) / len(times)
    label = "CPU" if device.type != "cuda" else "CUDA"
    print(f"benchmark label: {label}", flush=True)
    print(f"device: {device_name}", flush=True)
    print(f"staves_in_sample: {len(kept)}, skipped_short: {skipped}", flush=True)
    print(f"steps: {len(times)}, batch_cap: {batch_size}, accum: {accum}, amp: {use_amp}", flush=True)
    print(f"sec_per_step_mean: {mean:.4f}", flush=True)
    print(f"sec_per_step_min: {min(times):.4f}", flush=True)
    print(f"sec_per_step_max: {max(times):.4f}", flush=True)
    images = sum(len(item) for item in picks)
    print(f"images_per_sec: {images / sum(times):.2f}", flush=True)
    if utils:
        print(f"gpu_util_percent_max: {max(utils)}", flush=True)
    else:
        print("gpu_util_percent: not measured", flush=True)
    if device.type != "cuda":
        print("Это замер на процессоре, не на T4 и не на RTX 3050.", flush=True)
    print("Веса замера не записываются.", flush=True)


def main():
    _install_log()
    command = sys.argv[1] if len(sys.argv) > 1 else "train"
    if command == "train":
        train()
    elif command == "eval":
        evaluate()
    elif command == "benchmark":
        benchmark()
    elif command == "cache":
        rows = _read_rows()
        cache_rows(rows)
    elif command == "berceuse":
        _install_log()
        berceuse()
    else:
        raise SystemExit("команда: train, eval, benchmark, cache или berceuse")


if __name__ == "__main__":
    main()
