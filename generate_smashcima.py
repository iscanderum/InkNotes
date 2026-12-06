"""Handwritten staves from TRAIN MusicXML only.

Sources: MusiCorpus train, and OLiMPiC synthetic train when that archive
contains MusicXML. PrIMuS has no MusicXML and is not used. Validation,
official tests, and the philharmonic scans are never opened.
Writers 41-50 (MUSCIMA++ test writers) are excluded.
Images and the pickle stay under D:\\InkNotes-data.
"""

from __future__ import annotations

import json
import random
import tarfile
import time
import traceback
import xml.etree.ElementTree as ET
from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np

import smashcima.assets.glyphs.mung.extraction.get_line_endpoints as gle
import smashcima.assets.glyphs.muscima_pp.get_symbols as gs
from smashcima.geometry.Point import Point


def _safe_endpoints(mask: np.ndarray):
    assert len(mask.shape) == 2
    assert mask.dtype == np.uint8
    mask = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    skeleton = cv2.ximgproc.thinning(mask * 255) // 255
    kernel = np.ones((3, 3), dtype=np.uint8)
    kernel[1, 1] = 0
    neighbor_count = cv2.filter2D(src=skeleton, ddepth=-1, kernel=kernel)
    neighbor_count[skeleton != 1] = 0
    neighbor_count[neighbor_count != 1] = 0
    found = cv2.findNonZero(neighbor_count)
    if found is None:
        return []
    pts = np.asarray(found)
    if pts.ndim == 3:
        pts = pts[:, 0, :]
    return [Point(int(x), int(y)) for x, y in pts]


gle.get_line_endpoints = _safe_endpoints
gs.get_line_endpoints = _safe_endpoints

import smashcima as sc
from smashcima.geometry.units import mm_to_px
from smashcima.scene.Glyph import Glyph
from zeus.data.zeus_dataset import ZeusDatasetSample

from eval_hannoree_lmx import gold_from_musicxml
from inknotes_status import publish_status, write_status

MUSICORPUS_TRAIN = Path(r"D:\InkNotes-data\train\musicorpus\train")
OLIMPIC_ARCHIVE = Path(r"D:\InkNotes-data\models\olimpic-1.0-synthetic.2024-02-12.tar.gz")
OUT_DIR = Path(r"D:\InkNotes-data\train\smashcima")
PICKLE = OUT_DIR / "samples.train.pickle"
DONE_SOURCES = OUT_DIR / "done-sources.json"
LOG = Path(r"D:\InkNotes-data\logs\smashcima-gen.log")
SLICE = Path(r"D:\InkNotes-data\tmp\smashcima-slice.musicxml")

MAX_SAMPLES = 1600
MIN_SAMPLES = 150
BUDGET_SEC = 6 * 3600
MAX_SYSTEMS_PER_FILE = 6
MUSICORPUS_SHARE = 0.75


def note(message: str) -> None:
    line = time.strftime("%Y-%m-%d %H:%M:%S") + " " + message
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def forbid(path: Path) -> None:
    text = str(path).lower().replace("/", "\\")
    banned = ("philharmonic", "heldout", "held-out", "musicorpus-test", "samples.test", "samples.dev", "\\validation\\")
    for token in banned:
        if token in text:
            raise SystemExit(f"запрещённый источник {path}")


def local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def status(step: str, process: str = "running", state: str = "running", epochs=None) -> None:
    payload = {
        "stage": "smashcima-gen",
        "status": state,
        "epoch": "—",
        "step": step,
        "process": process,
        "note": (
            "PrIMuS без MusicXML, пропущен. Писари 1–40. "
            "Только учебные части. Срок генерации до 6 часов, затем дообучение."
        ),
        "epochs": epochs or [],
    }
    write_status(payload)


def publish(step: str, process: str = "running", state: str = "running") -> None:
    payload = {
        "stage": "smashcima-gen",
        "status": state,
        "epoch": "—",
        "step": step,
        "process": process,
        "note": (
            "PrIMuS без MusicXML, пропущен. Писари 1–40. "
            "Только учебные части. Бенч уже был: init 204 с, synth 3.3 с, render 1.8 с."
        ),
        "epochs": [],
    }
    publish_status(payload)


def load_done() -> set[str]:
    if not DONE_SOURCES.is_file():
        return set()
    return set(json.loads(DONE_SOURCES.read_text(encoding="utf-8")))


def save_checkpoint(samples: list, done: set[str]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    temporary = PICKLE.with_suffix(".pickle.tmp")
    temporary.write_bytes(__import__("pickle").dumps(samples, protocol=__import__("pickle").HIGHEST_PROTOCOL))
    temporary.replace(PICKLE)
    DONE_SOURCES.write_text(json.dumps(sorted(done), ensure_ascii=False), encoding="utf-8")


def musicorpus_files(rng: random.Random) -> list[Path]:
    files = sorted(MUSICORPUS_TRAIN.glob("*.musicxml"))
    for path in files:
        forbid(path)
    rng.shuffle(files)
    return files


def olimpic_files(limit: int) -> list[Path]:
    if limit <= 0 or not OLIMPIC_ARCHIVE.is_file():
        note("архив OLiMPiC synthetic недоступен, эту часть пропускаю")
        return []
    cache = OUT_DIR / "olimpic-train-xml"
    cache.mkdir(parents=True, exist_ok=True)
    prefix = "olimpic-1.0-synthetic/"
    found: list[Path] = []
    with tarfile.open(OLIMPIC_ARCHIVE, "r:gz") as archive:
        listing = archive.extractfile(prefix + "samples.train.txt").read().decode("utf-8").splitlines()
        listing = [line.strip() for line in listing if line.strip()]
        step = max(1, len(listing) // max(1, limit * 4))
        chosen = [line for line in listing[::step] if "test" not in line.lower() and "dev" not in line.lower()]
        wanted = {prefix + line + ".musicxml": line for line in chosen}
        seen = 0
        saw_xml = False
        for member in archive:
            seen += 1
            if member.name.endswith(".musicxml"):
                saw_xml = True
            line = wanted.get(member.name)
            if line:
                dest = cache / (line.replace("/", "_").replace("\\", "_") + ".musicxml")
                forbid(dest)
                if not dest.is_file():
                    payload = archive.extractfile(member)
                    if payload is None:
                        continue
                    dest.write_bytes(payload.read())
                found.append(dest)
                if len(found) >= limit:
                    break
            if not saw_xml and seen >= 2000:
                note("в архиве OLiMPiC нет MusicXML среди первых 2000 записей, эту часть пропускаю")
                return []
    note(f"OLiMPiC synthetic train musicxml {len(found)} из списка train {len(listing)}")
    return found


def slice_musicxml(path: Path, start: int, end: int) -> Path | None:
    tree = ET.parse(path)
    root = tree.getroot()
    parts = [element for element in list(root) if local(element.tag) == "part"]
    if len(parts) != 1:
        return None
    part = parts[0]
    measures = [element for element in list(part) if local(element.tag) == "measure"]
    if start < 0 or end > len(measures) or start >= end:
        return None
    if start == 0 and end == len(measures):
        return path
    state: dict[tuple[str, str], ET.Element] = {}
    for measure in measures[:start]:
        for child in measure:
            if local(child.tag) != "attributes":
                continue
            for item in child:
                key = local(item.tag)
                slot = item.get("number", "1") if key == "clef" else ""
                state[(key, slot)] = deepcopy(item)
    kept = [deepcopy(measure) for measure in measures[start:end]]
    first = kept[0]
    existing = next((child for child in first if local(child.tag) == "attributes"), None)
    if existing is None:
        existing = ET.Element("attributes")
        first.insert(0, existing)
    present = set()
    for item in list(existing):
        key = local(item.tag)
        slot = item.get("number", "1") if key == "clef" else ""
        present.add((key, slot))
    for key, item in state.items():
        if key not in present:
            existing.append(deepcopy(item))
    for child in list(part):
        if local(child.tag) == "measure":
            part.remove(child)
    for measure in kept:
        part.append(measure)
    SLICE.parent.mkdir(parents=True, exist_ok=True)
    tree.write(SLICE, encoding="utf-8", xml_declaration=True)
    return SLICE


def spaces_under(space) -> list:
    found = [space]
    for child in space.get_children():
        found.extend(spaces_under(child))
    return found


def glyph_boxes(page, staves) -> list:
    boxes = []
    for staff in staves:
        for space in spaces_under(staff.space):
            for glyph in Glyph.many_of(space, lambda item: item.space):
                try:
                    boxes.append(glyph.region.get_bbox_in_space(page.space))
                except Exception:
                    continue
    return boxes


def crop_system(bitmap: np.ndarray, page, staves, dpi: float, geom) -> bytes | None:
    setup, staff_h, step, first_center = geom
    indexes = [page.staves.index(staff) for staff in staves]
    first, last = min(indexes), max(indexes)
    top = first_center + first * step - max(step / 2, staff_h)
    bottom = first_center + last * step + max(step / 2, staff_h)
    if first == 0:
        top = 0.0
    if last == setup.staff_count - 1:
        bottom = setup.size.y
    left, right = 0.0, setup.size.x
    boxes = glyph_boxes(page, staves)
    if boxes:
        left = max(0.0, min(box.left for box in boxes) - 4)
        right = min(setup.size.x, max(box.right for box in boxes) + 4)
        top = max(0.0, min(top, min(box.top for box in boxes) - 2))
        bottom = min(setup.size.y, max(bottom, max(box.bottom for box in boxes) + 2))
    y0 = max(0, int(mm_to_px(top, dpi)))
    y1 = min(bitmap.shape[0], int(mm_to_px(bottom, dpi)))
    x0 = max(0, int(mm_to_px(left, dpi)))
    x1 = min(bitmap.shape[1], int(mm_to_px(right, dpi)))
    if y1 - y0 < 40 or x1 - x0 < 80:
        return None
    if (y1 - y0) > bitmap.shape[0] * 0.85 and len(staves) < setup.staff_count:
        return None
    crop = bitmap[y0:y1, x0:x1]
    alpha = crop[:, :, 3:4].astype(np.float32) / 255.0
    bgr = crop[:, :, :3].astype(np.float32) * alpha + 255.0 * (1.0 - alpha)
    image = bgr.astype(np.uint8)
    if float(image.mean()) > 250.0:
        return None
    ok, encoded = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    if not ok:
        return None
    return encoded.tobytes()


def attach_systems(model) -> None:
    original = model.notation_synthesizer.fill_page

    def fill_page(page, score, start_on_measure):
        systems = original(page, score, start_on_measure)
        cursor = 0
        assigned = []
        for system in systems:
            staves = page.staves[cursor:cursor + score.staff_count]
            cursor += score.staff_count
            assigned.append((system, staves))
        page.ink_systems = assigned
        return systems

    model.notation_synthesizer.fill_page = fill_page
    model.notation_synthesizer.disable_wrapping = False
    model.notation_synthesizer.respect_line_and_page_breaks = False


def geometry(model):
    setup = model.page_synthesizer.page_setup
    staff_h = float(model.page_synthesizer.stafflines_synthesizer.staff_height)
    content_h = setup.size.y - setup.padding_top - setup.padding_bottom
    step = (content_h - staff_h) / (setup.staff_count - 1)
    first_center = setup.padding_top + staff_h / 2
    return setup, staff_h, step, first_center


def synthesize_file(model, path: Path, geom, samples: list, writers: set[int]) -> int:
    forbid(path)
    started = time.perf_counter()
    scene = model(str(path))
    synth_sec = time.perf_counter() - started
    added = 0
    for page_index, page in enumerate(scene.pages):
        if added >= MAX_SYSTEMS_PER_FILE:
            break
        bitmap = None
        for system, staves in getattr(page, "ink_systems", []):
            if added >= MAX_SYSTEMS_PER_FILE:
                break
            if system.measure_count <= 0 or not staves:
                continue
            xml = slice_musicxml(path, system.first_measure_index, system.last_measure_index)
            if xml is None:
                continue
            text = gold_from_musicxml(xml)
            if not text or "\n" in text:
                continue
            if bitmap is None:
                bitmap = scene.render(page)
            image = crop_system(bitmap, page, staves, scene.dpi, geom)
            if image is None:
                continue
            name = f"smash/{path.stem}-p{page_index}-m{system.first_measure_index}-w{scene.mpp_writer}"
            samples.append(ZeusDatasetSample(name, image, text))
            writers.add(int(scene.mpp_writer))
            added += 1
    note(
        f"{path.name} writer {scene.mpp_writer} synth {synth_sec:.1f}s "
        f"systems {added} total {len(samples)}"
    )
    return added


def main() -> int:
    rng = random.Random(20261205)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    samples: list = []
    if PICKLE.is_file() and PICKLE.stat().st_size > 0:
        import pickle
        samples = pickle.loads(PICKLE.read_bytes())
        note(f"продолжаю, уже {len(samples)}")
    done = load_done()
    if len(samples) >= MAX_SAMPLES:
        note(f"уже {len(samples)}, генерация не нужна")
        publish(f"готово {len(samples)} станов", "завершено", "done")
        return 0
    publish("инициализация Smashcima, бенч уже завершён")
    started = time.perf_counter()
    model = sc.orchestration.BaseHandwrittenModel()
    writers = [writer for writer in model.mpp_style_domain.all_writers if writer <= 40]
    model.mpp_style_domain.all_styles = [str(writer) for writer in writers]
    attach_systems(model)
    geom = geometry(model)
    note(f"writers {len(writers)} init_sec {time.perf_counter() - started:.1f}")
    music_budget = int(MAX_SAMPLES * MUSICORPUS_SHARE)
    olimpic_budget = MAX_SAMPLES - music_budget
    sources = [("musicorpus", path) for path in musicorpus_files(rng)]
    sources += [("olimpic", path) for path in olimpic_files(olimpic_budget)]
    rng.shuffle(sources)
    used_writers: set[int] = set()
    music_n = 0
    olimpic_n = 0
    begun = time.perf_counter()
    for kind, path in sources:
        if len(samples) >= MAX_SAMPLES:
            break
        if time.perf_counter() - begun > BUDGET_SEC:
            note("исчерпан запас 6 часов на генерацию")
            break
        if kind == "musicorpus" and music_n >= music_budget:
            continue
        if kind == "olimpic" and olimpic_n >= olimpic_budget:
            continue
        key = str(path)
        if key in done:
            continue
        try:
            added = synthesize_file(model, path, geom, samples, used_writers)
        except Exception:
            note(f"пропуск {path.name}\n{traceback.format_exc()}")
            added = 0
        done.add(key)
        if kind == "musicorpus":
            music_n += added
        else:
            olimpic_n += added
        if len(done) % 20 == 0:
            save_checkpoint(samples, done)
            status(
                f"сгенерировано {len(samples)} / {MAX_SAMPLES}, "
                f"писарей {len(used_writers)}, MusiCorpus {music_n}, OLiMPiC {olimpic_n}"
            )
        if len(samples) == 0 and len(done) >= 8:
            note("первые 8 файлов не дали ни одного стана")
            publish("ошибка: пустые кропы", "ошибка кропа", "failed")
            return 2
    save_checkpoint(samples, done)
    elapsed = time.perf_counter() - begun
    step = (
        f"готово {len(samples)} станов за {elapsed / 60:.0f} мин, "
        f"писарей {len(used_writers)}, MusiCorpus {music_n}, OLiMPiC {olimpic_n}"
    )
    note(step)
    if len(samples) < MIN_SAMPLES:
        publish(step, "мало образцов", "failed")
        return 2
    publish(step, "завершено", "done")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        note(traceback.format_exc())
        publish("генерация упала", traceback.format_exc().splitlines()[-1], "failed")
        raise
