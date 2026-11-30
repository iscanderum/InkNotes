"""Проба сканов без расшифровки: Берлинская госбиблиотека и Дрезден.

Дальше по каталогу docs/MANUSCRIPTS_ONLINE.md идут RISM (has-iiif и рукопись),
затем Gallica, Бавария, Библиотека Конгресса и остальные. Здесь только начало:
не больше 2000 страниц, с паузой, в data/private. В git эти файлы не входят.
Обучение не запускается.

Берлин: OAI set musikhandschriften, затем IIIF, сторона 1200 пикселей.
Дрезден: OAI четырёх проектов Hofmusik, JPEG среднего размера из METS.
"""

import argparse
import json
import re
import subprocess
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import quote

from config import DATA_DIR

UA = "InkNotes/stage4 (research; non-commercial)"
PRIVATE = DATA_DIR / "private"
OAI = {"o": "http://www.openarchives.org/OAI/2.0/"}
SBB_OAI = "https://oai.sbb.berlin/"
SBB_MANIFEST = "https://content.staatsbibliothek-berlin.de/dc/{ppn}/manifest"
DRESDEN_OAI = "https://sachsen.digital/oai"
DRESDEN_SETS = (
    "project-dresden-court-music",
    "project-dresden-opera-archive",
    "project-dresden-court-church-music",
    "project-private-royal-music-collection",
)
PER_VOLUME = 20
PAUSE = 0.45
HARD_CAP = 2000
# Эти страницы в репозитории нет, и проба их не забирает. Они в списке never-train.
HELD_OUT_PAGE = re.compile(
    r"bach\s*p\s*967|mus\.?\s*ms\.?\s*bach\s*p\s*967|calvert|clarke.{0,40}1770|1770.{0,40}clarke|"
    r"fondo de m[uú]sica tradicional|jazzmus",
    re.IGNORECASE,
)


def _blocked(text):
    return bool(text and HELD_OUT_PAGE.search(text))


def _token(token):
    if "%" in token:
        return token
    return quote(token, safe="")


def _get(url, dest, timeout=90, attempts=4, referer=None):
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    code = "000"
    command = ["curl", "-sL", "--max-time", str(timeout), "-A", UA, "-o", str(dest), "-w", "%{http_code}"]
    if referer:
        command.extend(["-e", referer])
    command.append(url)
    for attempt in range(attempts):
        proc = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
        )
        code = (proc.stdout or "").strip()
        if code == "200" and dest.is_file() and dest.stat().st_size > 0:
            return code
        if code == "429":
            wait = 20 * (2 ** attempt)
            print(f"429 на {url[:80]}… жду {wait} с", flush=True)
            time.sleep(wait)
            continue
        break
    if dest.exists():
        dest.unlink()
    return code


def _xml(url):
    dest = Path("/tmp/inknotes-oai.xml")
    code = _get(url, dest, timeout=90)
    time.sleep(0.25)
    if code != "200":
        return None
    try:
        return ET.parse(dest).getroot()
    except ET.ParseError:
        return None


def _identifiers(root):
    if root is None:
        return [], None, None
    found = []
    for header in root.findall(".//o:header", OAI):
        identifier = header.findtext("o:identifier", default="", namespaces=OAI)
        specs = [item.text for item in header.findall("o:setSpec", OAI) if item.text]
        if identifier:
            found.append((identifier, specs))
    token_el = root.find(".//o:resumptionToken", OAI)
    token = token_el.text.strip() if token_el is not None and token_el.text else None
    size = token_el.get("completeListSize") if token_el is not None else None
    return found, token, size


def list_identifiers(base, set_name, limit_ids):
    url = f"{base}?verb=ListIdentifiers&metadataPrefix=oai_dc&set={quote(set_name)}"
    found = []
    seen = set()
    while url and len(found) < limit_ids:
        ids, token, size = _identifiers(_xml(url))
        if size and not found:
            print(f"{set_name}: в наборе около {size}", flush=True)
        for item, specs in ids:
            if item not in seen:
                seen.add(item)
                found.append((item, specs))
        if not token or len(found) >= limit_ids:
            break
        url = f"{base}?verb=ListIdentifiers&resumptionToken={_token(token)}"
    return found[:limit_ids]


def _shrink(url):
    # Ширина «1200,» этот сервер отвечает 429. Четверть кадра — обычный IIIF-размер и открывается.
    return url.replace("/full/full/", "/full/pct:25/").replace("/full/max/", "/full/pct:25/")


def _jpeg(url, dest, referer=None):
    if dest.is_file() and dest.stat().st_size > 8000 and dest.read_bytes()[:2] == b"\xff\xd8":
        return dest.stat().st_size
    code = _get(url, dest, attempts=2, referer=referer)
    if code == "200" and dest.is_file() and dest.stat().st_size > 8000 and dest.read_bytes()[:2] == b"\xff\xd8":
        time.sleep(PAUSE)
        return dest.stat().st_size
    if dest.exists():
        dest.unlink()
    time.sleep(PAUSE)
    return 0


def _append(row):
    PRIVATE.mkdir(parents=True, exist_ok=True)
    with (PRIVATE / "index.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _already():
    path = PRIVATE / "index.jsonl"
    if not path.is_file():
        return {}
    counts = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        counts[row["library"]] = counts.get(row["library"], 0) + 1
    return counts


def harvest_dresden(limit):
    saved = 0
    volumes = max(1, limit // PER_VOLUME + 8)
    identifiers = []
    for set_name in DRESDEN_SETS:
        need = volumes - len(identifiers)
        if need <= 0:
            break
        identifiers.extend((set_name, item) for item, _specs in list_identifiers(DRESDEN_OAI, set_name, need))
    seen = set()
    for set_name, identifier in identifiers:
        if saved >= limit:
            break
        if identifier in seen:
            continue
        seen.add(identifier)
        url = f"{DRESDEN_OAI}?verb=GetRecord&metadataPrefix=mets&identifier={quote(identifier, safe='')}"
        root = _xml(url)
        if root is None:
            print(f"Дрезден: нет METS {identifier}", flush=True)
            continue
        xml = ET.tostring(root, encoding="unicode")
        images = []
        for piece in xml.split('"'):
            if piece.startswith("https://digital.slub-dresden.de/data/kitodo/") and piece.endswith(".medium.jpg"):
                if piece not in images:
                    images.append(piece)
        if not images:
            continue
        title = ""
        for text in root.itertext():
            if text and "Instrumental" not in text and len(text.strip()) > 8:
                title = " ".join(text.split())
                break
        # Первый осмысленный mods:title надёжнее случайного текста.
        for node in root.iter():
            if node.tag.endswith("title") and node.text and node.text.strip():
                title = " ".join(node.text.split())
                break
        if _blocked(title) or _blocked(identifier) or _blocked(xml[:8000]):
            print(f"Дрезден: пропуск {identifier}, страница из списка never-train", flush=True)
            continue
        short = identifier.rsplit(":", 1)[-1].replace("id-", "")
        if any((PRIVATE / "dresden" / short).glob("*.jpg")):
            continue
        taken = 0
        for image_url in images:
            if saved >= limit or taken >= PER_VOLUME:
                break
            name = f"{taken + 1:04d}.jpg"
            dest = PRIVATE / "dresden" / short / name
            size = _jpeg(image_url, dest)
            if not size:
                continue
            _append({
                "library": "dresden",
                "set": set_name,
                "source_id": identifier,
                "title": title,
                "page": taken + 1,
                "file": str(dest.relative_to(PRIVATE)),
                "url": image_url,
                "bytes": size,
            })
            saved += 1
            taken += 1
            if saved % 25 == 0:
                print(f"Дрезден: {saved} страниц", flush=True)
    print(f"Дрезден готов: {saved}", flush=True)
    return saved


def _sbb_images(manifest):
    canvases = []
    if manifest.get("sequences"):
        canvases = manifest["sequences"][0].get("canvases") or []
    urls = []
    label = manifest.get("label")
    if isinstance(label, list):
        label = label[0].get("@value") if label and isinstance(label[0], dict) else str(label)
    if isinstance(label, dict):
        label = next(iter(label.values()), "")
    for canvas in canvases:
        images = canvas.get("images") or []
        if not images:
            continue
        resource = images[0].get("resource") or {}
        raw = resource.get("@id") or resource.get("id")
        if raw:
            urls.append(_shrink(raw))
    return str(label or ""), urls


def harvest_sbb(limit):
    saved = 0
    volumes = max(1, limit // PER_VOLUME + 8)
    # musikhandschriften встречается как setSpec внутри musiknoten, отдельным набором его может не быть.
    identifiers = [
        (item, specs)
        for item, specs in list_identifiers(SBB_OAI, "musiknoten", volumes * 4)
        if "musikhandschriften" in specs
    ]
    for identifier, _specs in identifiers:
        if saved >= limit:
            break
        ppn = identifier.rsplit(":", 1)[-1]
        if any((PRIVATE / "sbb" / ppn).glob("*.jpg")):
            continue
        manifest_url = SBB_MANIFEST.format(ppn=ppn)
        dest_manifest = Path("/tmp/inknotes-manifest.json")
        code = _get(manifest_url, dest_manifest, timeout=60)
        time.sleep(0.3)
        if code != "200":
            print(f"Берлин: манифест {ppn} HTTP {code}", flush=True)
            if code == "429":
                break
            continue
        try:
            manifest = json.loads(dest_manifest.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        title, images = _sbb_images(manifest)
        manifest_text = dest_manifest.read_text(encoding="utf-8", errors="replace")
        if _blocked(title) or _blocked(identifier) or _blocked(manifest_text[:12000]):
            print(f"Берлин: пропуск {ppn}, страница из списка never-train", flush=True)
            continue
        taken = 0
        blocked = False
        for image_url in images:
            if saved >= limit or taken >= PER_VOLUME:
                break
            dest = PRIVATE / "sbb" / ppn / f"{taken + 1:04d}.jpg"
            size = _jpeg(image_url, dest, referer="https://digital.staatsbibliothek-berlin.de/")
            if not size:
                blocked = True
                break
            _append({
                "library": "sbb",
                "set": "musikhandschriften",
                "source_id": identifier,
                "title": title,
                "page": taken + 1,
                "file": str(dest.relative_to(PRIVATE)),
                "url": image_url,
                "bytes": size,
                "manifest": manifest_url,
            })
            saved += 1
            taken += 1
            if saved % 25 == 0:
                print(f"Берлин: {saved} страниц", flush=True)
        if blocked and saved == 0:
            print("Берлин: картинки не отдаются, останавливаю эту библиотеку", flush=True)
            break
    print(f"Берлин готов: {saved}", flush=True)
    return saved


def main():
    parser = argparse.ArgumentParser(description="Проба сканов Берлина и Дрездена")
    parser.add_argument("--pages", type=int, default=1000, help="сколько страниц всего, не больше 2000")
    args = parser.parse_args()
    if args.pages < 1 or args.pages > HARD_CAP:
        raise SystemExit(f"проба от 1 до {HARD_CAP} страниц")
    have = _already()
    print(f"уже лежит: Берлин {have.get('sbb', 0)}, Дрезден {have.get('dresden', 0)}")
    half = args.pages // 2
    dresden_need = max(0, half - have.get("dresden", 0))
    sbb_need = max(0, half - have.get("sbb", 0))
    dresden = have.get("dresden", 0)
    sbb = have.get("sbb", 0)
    if dresden_need:
        dresden += harvest_dresden(dresden_need)
    if sbb_need:
        sbb += harvest_sbb(sbb_need)
    # Если одна библиотека молчит, вторая добирает остаток, но не выше запрошенного.
    if dresden + sbb < args.pages and sbb == have.get("sbb", 0):
        extra = args.pages - (dresden + sbb)
        dresden += harvest_dresden(extra)
    summary = {
        "requested": args.pages,
        "cap": HARD_CAP,
        "dresden_pages": dresden,
        "sbb_pages": sbb,
        "note": "Берлин: IIIF pct:25. Дрезден: средний JPEG из METS. Это проба, не весь фонд.",
    }
    (PRIVATE / "probe.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
