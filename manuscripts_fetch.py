"""Загрузка рукописей с расшифровкой для этапа 4.

Обучение здесь не запускается. Файлы ложатся в data/raw/stage4/ и в git не входят.
У каждого корпуса появляется manifest.json и samples.jsonl.

В строке образца:
  id, image, gt, gt_kind, split
image и gt — пути от папки корпуса, либо короткая метка класса.
gt_kind: musicxml, sequence, symbol, strokes, abc, mei.
Картинки средневековых и бетховенских факсимиле сюда не качаются: права у держателей.
"""

import argparse
import json
import subprocess
import zipfile
from pathlib import Path
from urllib.parse import quote

from config import RAW_DIR

UA = "InkNotes/stage4 (research; non-commercial)"
ROOT = RAW_DIR / "stage4"
MUSICORPUS_URL = (
    "https://lindat.mff.cuni.cz/repository/server/api/core/bitstreams/handle/"
    "20.500.12800/1-6147/musicorpus_v1.0.zip?sequence=2&isAllowed=y"
)
BARO_URLS = [
    "http://pages.cvc.uab.es/abaro/datasets/MUSCIMA_ABARO.zip",
    "https://github.com/apacha/OMR-Datasets/releases/download/datasets/BaroMuscima.zip",
]
LLINAS_URL = "http://pages.cvc.uab.es/abaro/datasets/ABaro_HistoricalScores.zip"
HOMUS_URL = "https://github.com/apacha/OMR-Datasets/releases/download/datasets/HOMUS.zip"
HOMUS2_URL = "https://github.com/apacha/OMR-Datasets/releases/download/datasets/HOMUS-2.0.zip"
FORNES_URL = "https://github.com/apacha/OMR-Datasets/releases/download/datasets/Music_Symbols.zip"
DEBUSSY = {
    "fullpage": "https://huggingface.co/datasets/HugoSchtr/debussy-omr-fullpage-lvl/resolve/main/data/test-00000-of-00001.parquet",
    "system": "https://huggingface.co/datasets/HugoSchtr/debussy-omr-system-lvl/resolve/main/data/test-00000-of-00001.parquet",
}
VECTORS_API = "https://huggingface.co/api/datasets/Dddixyy/music-ocr-vectors"
VECTORS_RESOLVE = "https://huggingface.co/datasets/Dddixyy/music-ocr-vectors/resolve/main/"


def _curl(args):
    subprocess.check_call(["curl", "-L", "--fail", "--retry", "4", "--retry-delay", "2", "-A", UA, *args])


def download(url, dest):
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 1000:
        print(f"уже есть {dest.name}, {dest.stat().st_size / 1e6:.1f} МБ")
        return dest
    partial = dest.with_suffix(dest.suffix + ".part")
    print(f"качаю {dest.name}")
    _curl(["-o", str(partial), url])
    partial.replace(dest)
    print(f"готово {dest.name}, {dest.stat().st_size / 1e6:.1f} МБ")
    return dest


def head(url):
    proc = subprocess.run(
        ["curl", "-sI", "-L", "--max-time", "40", "-A", UA, "-w", "%{http_code}", "-o", "/tmp/inknotes-head.txt", url],
        check=False,
        capture_output=True,
        text=True,
    )
    code = (proc.stdout or "").strip()[-3:]
    length = None
    text = Path("/tmp/inknotes-head.txt").read_text(errors="replace") if Path("/tmp/inknotes-head.txt").is_file() else ""
    for line in text.splitlines():
        if line.lower().startswith("content-length:"):
            try:
                length = int(line.split(":", 1)[1].strip())
            except ValueError:
                length = None
    return code, length


def safe_extract(archive, dest):
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as zf:
        for info in zf.infolist():
            parts = Path(info.filename).parts
            if info.filename.startswith("/") or ".." in parts:
                raise SystemExit(f"плохой путь в архиве: {info.filename}")
        zf.extractall(dest)


def write_index(folder, manifest, rows):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    with (folder / "samples.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"{manifest['corpus']}: образцов {len(rows)}")


def clone(url, dest, branch=None):
    dest = Path(dest)
    if (dest / ".git").is_dir():
        print(f"уже склонирован {dest}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["git", "clone", "--depth", "1"]
    if branch:
        cmd.extend(["--branch", branch])
    cmd.extend([url, str(dest)])
    print("клонирую", url)
    subprocess.check_call(cmd)


def _rel(path, root):
    return str(path.relative_to(root))


def fetch_musicorpus(download_zip):
    folder = ROOT / "musicorpus"
    folder.mkdir(parents=True, exist_ok=True)
    code, length = head(MUSICORPUS_URL)
    note = {
        "corpus": "musicorpus",
        "url": MUSICORPUS_URL,
        "http": code,
        "bytes": length,
        "license": "CC BY-NC-SA 4.0",
        "stored": False,
    }
    print(f"MusiCorpus: HTTP {code}, байт {length}")
    if code != "200" or not length or length < 1_000_000_000:
        raise SystemExit("MusiCorpus не отдал заголовок архива")
    if not download_zip:
        note["why"] = "Архив около 14 ГиБ. Заголовок проверен, сам файл не сохранён. Для загрузки: python manuscripts_fetch.py musicorpus --download"
        (folder / "manifest.json").write_text(json.dumps(note, ensure_ascii=False, indent=2), encoding="utf-8")
        return
    archive = download(MUSICORPUS_URL, folder / "musicorpus_v1.0.zip")
    note["stored"] = True
    note["file"] = archive.name
    (folder / "manifest.json").write_text(json.dumps(note, ensure_ascii=False, indent=2), encoding="utf-8")


def fetch_baro():
    folder = ROOT / "baromuscima"
    archive = folder / "BaroMuscima.zip"
    last_error = None
    for url in BARO_URLS:
        try:
            download(url, archive)
            break
        except subprocess.CalledProcessError as exc:
            last_error = exc
    if not archive.is_file():
        raise SystemExit(f"Baró не скачался: {last_error}")
    unpacked = folder / "src"
    if not (unpacked / "images").is_dir():
        safe_extract(archive, unpacked)
    rows = []
    for image in sorted((unpacked / "images").rglob("*.png")):
        split = image.parent.name
        stem = image.stem
        string_gt = unpacked / "gt string" / split / f"{stem}.txt"
        position = unpacked / "gt position" / split / f"{stem}.txt"
        rows.append({
            "id": f"{split}/{stem}",
            "image": _rel(image, folder),
            "gt": _rel(string_gt, folder) if string_gt.is_file() else None,
            "gt_position": _rel(position, folder) if position.is_file() else None,
            "gt_kind": "sequence",
            "split": split,
        })
    write_index(folder, {
        "corpus": "baromuscima",
        "license": "CC BY-NC-SA 4.0",
        "source": BARO_URLS[0],
        "mirror": BARO_URLS[1],
        "cite": "Baró, Riba, Calvo-Zaragoza, Fornés, Pattern Recognition Letters 2019",
        "samples": len(rows),
    }, rows)


def fetch_llinas():
    folder = ROOT / "llinas"
    archive = download(LLINAS_URL, folder / "ABaro_HistoricalScores.zip")
    unpacked = folder / "src"
    if not any(unpacked.rglob("*.png")):
        safe_extract(archive, unpacked)
    images = {_path.stem: _path for _path in unpacked.rglob("*.png")}
    rows = []
    for thresh in sorted(unpacked.rglob("gt_final.*.thresh")):
        split = thresh.name.split(".")[1]
        for line in thresh.read_text(encoding="utf-8", errors="replace").splitlines():
            if "$" not in line:
                continue
            stem, sequence = line.split("$", 1)
            image = images.get(stem)
            gt_path = folder / "gt" / split / f"{stem}.txt"
            gt_path.parent.mkdir(parents=True, exist_ok=True)
            gt_path.write_text(sequence, encoding="utf-8")
            rows.append({
                "id": f"{split}/{stem}",
                "image": _rel(image, folder) if image else None,
                "gt": _rel(gt_path, folder),
                "gt_kind": "sequence",
                "split": split,
            })
    write_index(folder, {
        "corpus": "llinas",
        "license": "CC BY-NC-SA 4.0",
        "source": LLINAS_URL,
        "cite": "Baró, Badal, Fornés, ICFHR 2020",
        "samples": len(rows),
    }, rows)


def _fetch_homus(url, name):
    folder = ROOT / "homus" / name
    archive = download(url, folder / f"{name}.zip")
    unpacked = folder / "src"
    if not any(unpacked.rglob("*.txt")):
        safe_extract(archive, unpacked)
    rows = []
    for stroke in sorted(unpacked.rglob("*.txt")):
        rows.append({
            "id": f"{name}/{stroke.parent.name}/{stroke.stem}",
            "image": None,
            "file": _rel(stroke, folder),
            "gt": stroke.parent.name,
            "gt_kind": "strokes",
        })
    write_index(folder, {
        "corpus": f"homus-{name}",
        "license": "для исследований, цитировать Calvo-Zaragoza и Oncina, ICPR 2014",
        "source": url,
        "samples": len(rows),
        "note": "Это траектории штрихов, не страницы. Картинки из них уже рисует prepare_data.py.",
    }, rows)


def fetch_fornes():
    folder = ROOT / "fornes"
    archive = download(FORNES_URL, folder / "Music_Symbols.zip")
    unpacked = folder / "src"
    if not any(unpacked.rglob("*.bmp")):
        safe_extract(archive, unpacked)
    rows = []
    for image in sorted(unpacked.rglob("*.bmp")):
        rows.append({
            "id": f"{image.parent.name}/{image.stem}",
            "image": _rel(image, folder),
            "gt": image.parent.name,
            "gt_kind": "symbol",
        })
    write_index(folder, {
        "corpus": "fornes",
        "license": "для исследований, цитировать Fornés et al.",
        "source": FORNES_URL,
        "samples": len(rows),
    }, rows)


def _image_bytes(value):
    if isinstance(value, dict):
        raw = value.get("bytes")
        return bytes(raw) if raw else None
    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value)
    return None


def _text_column(names):
    for candidate in ("musicxml", "xml", "transcription", "text", "mei", "kern", "label"):
        if candidate in names:
            return candidate
    return None


def _extract_parquet(path, folder, split_name):
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise SystemExit(
            "Для Дебюсси нужен pyarrow, совместимый с установленным numpy. "
            "Поставьте pyarrow==16.1.0, не обновляя numpy."
        ) from exc

    table = pq.read_table(path)
    names = list(table.column_names)
    print(f"{path.name}: столбцы {names}, строк {table.num_rows}")
    image_name = next((name for name in names if "image" in name.lower()), None)
    text_name = _text_column(names)
    if not image_name or not text_name:
        raise SystemExit(f"в {path.name} не вижу картинку и расшифровку: {names}")
    rows = []
    images = table.column(image_name).to_pylist()
    texts = table.column(text_name).to_pylist()
    for index, (image, text) in enumerate(zip(images, texts)):
        raw = _image_bytes(image)
        if not raw or not isinstance(text, str):
            continue
        stem = f"{split_name}-{index:04d}"
        image_path = folder / "images" / f"{stem}.jpg"
        gt_path = folder / "gt" / f"{stem}.musicxml"
        image_path.parent.mkdir(parents=True, exist_ok=True)
        gt_path.parent.mkdir(parents=True, exist_ok=True)
        if not image_path.is_file():
            image_path.write_bytes(raw)
        if not gt_path.is_file():
            gt_path.write_text(text, encoding="utf-8")
        rows.append({
            "id": stem,
            "image": _rel(image_path, folder),
            "gt": _rel(gt_path, folder),
            "gt_kind": "musicxml",
            "split": split_name,
        })
    return rows


def fetch_debussy():
    folder = ROOT / "debussy"
    rows = []
    for name, url in DEBUSSY.items():
        archive = download(url, folder / f"{name}.parquet")
        rows.extend(_extract_parquet(archive, folder, name))
    write_index(folder, {
        "corpus": "debussy",
        "license": "CC BY 4.0; картинки с Gallica, для ИИ у BnF только некоммерческая наука и подпись источника",
        "source": "https://huggingface.co/datasets/HugoSchtr/debussy-omr-fullpage-lvl",
        "samples": len(rows),
    }, rows)


def fetch_vectors():
    folder = ROOT / "music-ocr-vectors"
    payload = json.loads(subprocess.check_output(
        ["curl", "-fsSL", "--max-time", "60", "-A", UA, VECTORS_API],
        text=True,
    ))
    names = [item["rfilename"] for item in payload.get("siblings", [])]
    wanted = [name for name in names if name.endswith(".png") or name.endswith("metadata.jsonl")]
    print(f"music-ocr-vectors: файлов в карточке {len(names)}, беру {len(wanted)}")
    for name in wanted:
        dest = folder / "src" / name
        if dest.is_file() and dest.stat().st_size > 0:
            continue
        download(VECTORS_RESOLVE + quote(name, safe="/"), dest)
    rows = []
    for meta in sorted((folder / "src").rglob("metadata.jsonl")):
        for line in meta.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            image = meta.parent / item["file_name"]
            stem = Path(item["file_name"]).stem
            gt_path = folder / "gt" / f"{stem}.abc"
            ly_path = folder / "gt" / f"{stem}.ly"
            gt_path.parent.mkdir(parents=True, exist_ok=True)
            gt_path.write_text(item.get("abc") or "", encoding="utf-8")
            ly_path.write_text(item.get("lilypond") or item.get("ground_truth") or "", encoding="utf-8")
            rows.append({
                "id": stem,
                "image": _rel(image, folder) if image.is_file() else None,
                "gt": _rel(gt_path, folder),
                "gt_lilypond": _rel(ly_path, folder),
                "gt_kind": "abc",
            })
    write_index(folder, {
        "corpus": "music-ocr-vectors",
        "license": "по карточке HF свободно для исследований и коммерции; перед коммерцией сверить карточку",
        "source": "https://huggingface.co/datasets/Dddixyy/music-ocr-vectors",
        "samples": len(rows),
        "note": "Современные рисунки от руки, не исторические автографы.",
    }, rows)


def _index_tree(folder, scan, corpus, source, license_note, suffixes, gt_kind, note):
    rows = []
    for path in sorted(scan.rglob("*")):
        if ".git" in path.parts or not path.is_file():
            continue
        if path.suffix.lower() not in suffixes:
            continue
        rows.append({
            "id": _rel(path, folder),
            "image": None,
            "gt": _rel(path, folder),
            "gt_kind": gt_kind,
        })
    write_index(folder, {
        "corpus": corpus,
        "license": license_note,
        "source": source,
        "samples": len(rows),
        "note": note,
    }, rows)


def fetch_polyphony():
    folder = ROOT / "measuring-polyphony"
    clone("https://github.com/MeasuringPolyphony/mp-music-files.git", folder / "src")
    rows = []
    for path in sorted((folder / "src").rglob("*")):
        if ".git" in path.parts or not path.is_file():
            continue
        if path.suffix.lower() == ".xml":
            kind = "musicxml"
        elif path.suffix.lower() == ".sib":
            kind = "sibelius"
        elif path.suffix.lower() in {".mei", ".musicxml"}:
            kind = "mei"
        else:
            continue
        rows.append({"id": _rel(path, folder), "image": None, "gt": _rel(path, folder), "gt_kind": kind})
    write_index(folder, {
        "corpus": "measuring-polyphony",
        "license": "CC BY 3.0",
        "source": "https://github.com/MeasuringPolyphony/mp-music-files",
        "samples": len(rows),
        "note": "В открытом репозитории лежат MusicXML и Sibelius, не отдельная пачка MEI. Факсимиле у библиотек.",
    }, rows)


def fetch_beethoven():
    folder = ROOT / "beethoven-werkstatt"
    clone("https://github.com/beethovenswerkstatt/data.git", folder / "src", branch="dev")
    rows = []
    for path in sorted((folder / "src").rglob("*")):
        if ".git" in path.parts or not path.is_file():
            continue
        suffix = path.suffix.lower()
        if suffix == ".mei":
            kind = "mei"
        elif suffix == ".svg":
            kind = "svg"
        elif suffix == ".xml":
            head = path.read_text(encoding="utf-8", errors="replace")[:500].lower()
            if "mei" not in head:
                continue
            kind = "mei"
        else:
            continue
        rows.append({"id": _rel(path, folder), "image": None, "gt": _rel(path, folder), "gt_kind": kind})
    write_index(folder, {
        "corpus": "beethoven-werkstatt",
        "license": "смотреть LICENSE репозитория; факсимиле Beethoven-Haus без разрешения не копировать",
        "source": "https://github.com/beethovenswerkstatt/data",
        "samples": len(rows),
        "note": "Скачаны MEI и SVG из репозитория. Картинки с сайта проекта не брались.",
    }, rows)


def fetch_cantus():
    folder = ROOT / "cantus"
    clone("https://github.com/dact-chant/CantusCorpus.git", folder / "src")
    page = subprocess.check_output(
        ["curl", "-fsSL", "--max-time", "40", "-A", UA, "https://cantus.simssa.ca/manifests/"],
        text=True,
        errors="replace",
    )
    manifests = []
    for line in page.splitlines():
        if "http" in line and "manifest" in line:
            start = line.find("http")
            end = line.find("<", start)
            url = line[start:end].strip()
            if url.startswith("http"):
                manifests.append(url)
    (folder / "manifests.txt").write_text("\n".join(manifests) + "\n", encoding="utf-8")
    probe = {"tried": [], "opened": None}
    for url in manifests:
        if "gallica.bnf.fr" in url:
            continue
        probe["tried"].append(url)
        try:
            body = subprocess.check_output(["curl", "-fsSL", "--max-time", "40", "-A", UA, url])
        except subprocess.CalledProcessError:
            continue
        image = _first_iiif_image(body)
        if not image:
            continue
        dest = folder / "iiif-probe.jpg"
        try:
            download(image, dest)
        except subprocess.CalledProcessError:
            continue
        if dest.is_file() and dest.read_bytes()[:2] == b"\xff\xd8":
            probe["opened"] = image
            break
        dest.unlink(missing_ok=True)
        if len(probe["tried"]) >= 4:
            break
    chants = download(
        "https://github.com/dact-chant/CantusCorpus/releases/download/v1.0/chants.csv",
        folder / "chants.csv",
    )
    sources = download(
        "https://github.com/dact-chant/CantusCorpus/releases/download/v1.0/sources.csv",
        folder / "sources.csv",
    )
    write_index(folder, {
        "corpus": "cantus",
        "license": "CantusCorpus: CC BY-NC-SA 4.0; картинки — права держателей",
        "source": "https://github.com/dact-chant/CantusCorpus/releases/tag/v1.0",
        "samples": 2,
        "chants_bytes": chants.stat().st_size,
        "sources_bytes": sources.stat().st_size,
        "manifests": len(manifests),
        "note": "Сам git-репозиторий — скрипты сборки, тексты распевов в chants.csv релиза v1.0. "
        "Невмы, не нотация XIX–XX вв. Манифесты IIIF в manifests.txt. "
        f"Проба одной картинки: {probe['opened'] or 'не открылась'}.",
    }, [
        {"id": "chants", "image": None, "gt": "chants.csv", "gt_kind": "chant-text"},
        {"id": "sources", "image": None, "gt": "sources.csv", "gt_kind": "chant-text"},
    ])
    (folder / "iiif-probe.json").write_text(json.dumps(probe, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Cantus: манифестов {len(manifests)}, картинка {probe['opened']}")


def _first_iiif_image(body):
    text = body.decode("utf-8", errors="replace")
    if text[:1] not in "{[":
        return None
    data = json.loads(text)
    canvases = []
    if data.get("sequences"):
        canvases = data["sequences"][0].get("canvases") or []
    elif data.get("items"):
        canvases = data["items"]
    if not canvases:
        return None
    canvas = canvases[0]
    if canvas.get("images"):
        resource = canvas["images"][0].get("resource") or {}
        return _shrink(resource.get("@id") or resource.get("id"))
    try:
        body = canvas["items"][0]["items"][0]["body"]
    except (KeyError, IndexError, TypeError):
        return None
    if isinstance(body, list):
        body = body[0]
    return _shrink(body.get("id") or body.get("@id"))


def _shrink(url):
    if not url:
        return None
    return (
        url.replace("/full/full/", "/full/800,/")
        .replace("/full/max/", "/full/800,/")
        .replace("/full/!800,800/", "/full/800,/")
    )


def check():
    targets = [
        ("musicorpus", MUSICORPUS_URL),
        ("baro", BARO_URLS[0]),
        ("baro-mirror", BARO_URLS[1]),
        ("llinas", LLINAS_URL),
        ("homus", HOMUS_URL),
        ("homus2", HOMUS2_URL),
        ("fornes", FORNES_URL),
        ("debussy-full", DEBUSSY["fullpage"]),
        ("debussy-system", DEBUSSY["system"]),
        ("vectors-api", VECTORS_API),
        ("polyphony", "https://github.com/MeasuringPolyphony/mp-music-files"),
        ("beethoven", "https://github.com/beethovenswerkstatt/data"),
        ("cantus", "https://github.com/dact-chant/CantusCorpus"),
        ("cantus-manifests", "https://cantus.simssa.ca/manifests/"),
    ]
    for name, url in targets:
        code, length = head(url)
        size = f"{length / 1e6:.1f} МБ" if length else "—"
        print(f"{name:18} HTTP {code:4} {size:14} {url}")


def main():
    parser = argparse.ArgumentParser(description="Загрузка корпусов этапа 4, без обучения")
    parser.add_argument(
        "command",
        choices=(
            "check", "all", "musicorpus", "baromuscima", "llinas", "homus", "fornes",
            "debussy", "vectors", "polyphony", "beethoven", "cantus",
        ),
    )
    parser.add_argument("--download", action="store_true", help="для musicorpus: сохранить архив 14 ГиБ")
    args = parser.parse_args()
    if args.command == "check":
        check()
        return
    steps = {
        "musicorpus": lambda: fetch_musicorpus(args.download),
        "baromuscima": fetch_baro,
        "llinas": fetch_llinas,
        "homus": lambda: (_fetch_homus(HOMUS_URL, "v1"), _fetch_homus(HOMUS2_URL, "v2")),
        "fornes": fetch_fornes,
        "debussy": fetch_debussy,
        "vectors": fetch_vectors,
        "polyphony": fetch_polyphony,
        "beethoven": fetch_beethoven,
        "cantus": fetch_cantus,
    }
    if args.command == "all":
        # MusiCorpus и JAZZMUS в эту загрузку не входят: в подготовленной учёбе их нет.
        # FMT folk, Calvert 1812, Clarke 1770 и Bach P 967 сюда не качаются вообще.
        print("Пропуск: MusiCorpus, JAZZMUS, FMT, Calvert 1812, Clarke 1770, Bach P 967.", flush=True)
        for name in ("baromuscima", "llinas", "homus", "fornes", "vectors", "debussy", "polyphony", "cantus", "beethoven"):
            print(f"\n== {name} ==")
            steps[name]()
        return
    steps[args.command]()


if __name__ == "__main__":
    main()
