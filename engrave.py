"""Наборщик: вырезанные знаки по порядку -> файл, который открывает Sibelius.

Sibelius берёт MusicXML: Файл -> Импорт -> MusicXML.
Каждая картинка — один знак. Имена файлов задают порядок.
Ключ в начале партии переключает скрипичный, альтовый или басовый.
Высота берётся по головке относительно линеек, не из названия класса.
"""

import argparse
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from xml.dom import minidom

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch
from PIL import Image

from config import IMAGE_SIZE, SLUG_TO_RU
from images import letterbox, load_image_tensor, open_grayscale
from model import load_trained
from pdf_score import pages_to_crops

# Длительность в долях, где шестнадцатая = 2. Так точка не даёт дробь.
DURATION = {
    "whole": 32,
    "half": 16,
    "quarter": 8,
    "eighth": 4,
    "sixteenth": 2,
    "quarter_rest": 8,
    "eighth_rest": 4,
}
TYPE_NAME = {
    32: "whole",
    16: "half",
    8: "quarter",
    4: "eighth",
    2: "16th",
}
CLEF = {
    "g_clef": ("G", "2", "B", 4),
    "c_clef": ("C", "3", "C", 4),
    "f_clef": ("F", "4", "D", 3),
}
STEPS = ["C", "D", "E", "F", "G", "A", "B"]
DIVISIONS = 8
MEASURE_LENGTH = 32  # 4/4 при divisions=8


def _probs(image, model, classes, device):
    framed = letterbox(image.convert("L"), IMAGE_SIZE)
    array = np.asarray(framed, dtype=np.float32) / 255.0
    if float(array.mean()) > 0.5:
        array = 1.0 - array
    tensor = torch.from_numpy(array).unsqueeze(0).unsqueeze(0).to(device)
    with torch.no_grad():
        probs = torch.softmax(model(tensor), dim=1)[0].cpu()
    index = int(probs.argmax())
    return classes[index], float(probs[index])


def classify(path, model, classes, device):
    return _probs(open_grayscale(path), model, classes, device)


def find_staff(image):
    """Пять линеек: строки, где серая черта идёт почти через всю ширину."""
    array = np.asarray(image.convert("L"))
    line = ((array > 170) & (array < 245)).mean(axis=1)
    peaks = []
    for y in range(1, len(line) - 1):
        if line[y] >= 0.45 and line[y] >= line[y - 1] and line[y] >= line[y + 1]:
            if not peaks or y - peaks[-1] > 2:
                peaks.append(y)
    if len(peaks) < 5:
        return None
    best = None
    for start in range(len(peaks) - 4):
        group = peaks[start : start + 5]
        gaps = [group[i + 1] - group[i] for i in range(4)]
        if max(gaps) - min(gaps) > 3:
            continue
        if best is None or min(gaps) > best[0]:
            best = (min(gaps), group)
    return None if best is None else best[1]


def notehead_y(image, lines):
    """Головка темнее и шире штиля. Берём самую тёмную широкую строку между линейками."""
    array = np.asarray(image.convert("L"))
    ink = array < 80
    scores = ink.sum(axis=1)
    for y in lines:
        lo, hi = max(0, y - 1), min(len(scores), y + 2)
        scores[lo:hi] = 0
    if scores.max() < 2:
        return None
    return int(scores.argmax())


def pitch_of(head_y, lines):
    middle = lines[2]
    gap = (lines[4] - lines[0]) / 4
    # В картинке вверх — это меньший y.
    return int(round((middle - head_y) / (gap / 2)))


def name_pitch(step_index_from_middle, clef_step, clef_octave):
    base = clef_octave * 7 + STEPS.index(clef_step)
    got = base + step_index_from_middle
    return STEPS[got % 7], got // 7


def write_musicxml(events, destination):
    score = ET.Element("score-partwise", version="3.1")
    part_list = ET.SubElement(score, "part-list")
    score_part = ET.SubElement(part_list, "score-part", id="P1")
    ET.SubElement(score_part, "part-name").text = "Партия"
    part = ET.SubElement(score, "part", id="P1")
    measure_no = 1
    measure = ET.SubElement(part, "measure", number=str(measure_no))
    attributes = ET.SubElement(measure, "attributes")
    ET.SubElement(attributes, "divisions").text = str(DIVISIONS)
    key = ET.SubElement(attributes, "key")
    ET.SubElement(key, "fifths").text = "0"
    time = ET.SubElement(attributes, "time")
    ET.SubElement(time, "beats").text = "4"
    ET.SubElement(time, "beat-type").text = "4"
    used = 0
    clef_sign, clef_line, clef_step, clef_oct = CLEF["g_clef"]
    written_clef = False

    def ensure_clef():
        nonlocal written_clef
        if written_clef:
            return
        clef = ET.SubElement(attributes, "clef")
        ET.SubElement(clef, "sign").text = clef_sign
        ET.SubElement(clef, "line").text = clef_line
        written_clef = True

    def new_measure():
        nonlocal measure, measure_no, used, attributes, written_clef
        measure_no += 1
        measure = ET.SubElement(part, "measure", number=str(measure_no))
        used = 0
        attributes = None
        written_clef = True

    pending = None
    for event in events:
        kind = event["kind"]
        if kind in CLEF:
            clef_sign, clef_line, clef_step, clef_oct = CLEF[kind]
            if attributes is not None and not written_clef:
                ensure_clef()
            else:
                attrs = ET.SubElement(measure, "attributes")
                clef = ET.SubElement(attrs, "clef")
                ET.SubElement(clef, "sign").text = clef_sign
                ET.SubElement(clef, "line").text = clef_line
                written_clef = True
            continue
        if kind == "barline":
            if used:
                new_measure()
            continue
        if kind in ("sharp", "flat", "natural"):
            pending = kind
            continue
        if kind == "dot":
            continue
        ensure_clef()
        duration = DURATION.get(kind)
        if duration is None:
            continue
        dotted = event.get("dot")
        if dotted:
            duration = duration * 3 // 2
        if used and used + duration > MEASURE_LENGTH:
            new_measure()
            ensure_clef()
        note = ET.SubElement(measure, "note")
        if kind.endswith("rest"):
            ET.SubElement(note, "rest")
        else:
            step, octave = name_pitch(event["delta"], clef_step, clef_oct)
            pitch = ET.SubElement(note, "pitch")
            ET.SubElement(pitch, "step").text = step
            alter = {"sharp": 1, "flat": -1, "natural": 0}.get(pending)
            if alter:
                ET.SubElement(pitch, "alter").text = str(alter)
            ET.SubElement(pitch, "octave").text = str(octave)
            if alter:
                ET.SubElement(note, "accidental").text = pending
            pending = None
        ET.SubElement(note, "duration").text = str(duration)
        base = duration * 2 // 3 if dotted else duration
        ET.SubElement(note, "type").text = TYPE_NAME[base]
        if dotted:
            ET.SubElement(note, "dot")
        used += duration
        if used >= MEASURE_LENGTH:
            new_measure()
    xml = ET.tostring(score, encoding="unicode")
    pretty = minidom.parseString(xml).toprettyxml(indent="  ")
    destination.write_text(pretty, encoding="utf-8")


def read_symbol(path, model, classes, device):
    kind, confidence = classify(path, model, classes, device)
    image = open_grayscale(path)
    event = {"kind": kind, "confidence": confidence, "path": path, "delta": 0}
    if kind in DURATION and not kind.endswith("rest"):
        lines = find_staff(image)
        if lines is None:
            event["pitch"] = None
        else:
            head = notehead_y(image, lines)
            if head is None:
                event["pitch"] = None
            else:
                event["delta"] = pitch_of(head, lines)
                event["pitch"] = name_pitch(event["delta"], *CLEF.get("g_clef")[2:])
    return event


def engrave(paths, destination):
    model, checkpoint, device = load_trained()
    classes = checkpoint["classes"]
    events = []
    # Точка относится к предыдущей ноте.
    for path in paths:
        event = read_symbol(path, model, classes, device)
        if event["kind"] == "dot" and events and events[-1]["kind"] in DURATION:
            events[-1]["dot"] = True
            print(f"{path.name}: точка к предыдущему знаку")
            continue
        events.append(event)
        title = SLUG_TO_RU.get(event["kind"], event["kind"])
        extra = ""
        if event.get("pitch"):
            step, octave = name_pitch(event["delta"], "B", 4)
            extra = f"  (пока в скрипичном: {step}{octave}, ключ применится в файле)"
        print(f"{path.name}: {title}  {event['confidence']:.0%}{extra}")
    write_musicxml(events, destination)
    print(f"Файл для Sibelius: {destination}")
    return events


def engrave_pdf(path, destination):
    """PDF страницы партии -> MusicXML. Знаки идут как на листе: стан за станом, слева направо."""
    model, checkpoint, device = load_trained()
    classes = checkpoint["classes"]
    crops = pages_to_crops(path)
    if not crops:
        raise SystemExit(f"В {path} не нашлось нотных станов.")
    events = []
    for crop in crops:
        kind, confidence = _probs(crop["image"], model, classes, device)
        event = {"kind": kind, "confidence": confidence, "delta": 0}
        if kind in DURATION and not kind.endswith("rest"):
            head = notehead_y(crop["image"], crop["staff_lines"])
            if head is not None:
                event["delta"] = pitch_of(head, crop["staff_lines"])
        if kind == "dot" and events and events[-1]["kind"] in DURATION:
            events[-1]["dot"] = True
            print(f"стр.{crop['page']} стан {crop['staff']}: точка к предыдущему знаку")
            continue
        events.append(event)
        title = SLUG_TO_RU.get(kind, kind)
        pitch = ""
        if kind in DURATION and not kind.endswith("rest"):
            step, octave = name_pitch(event["delta"], "B", 4)
            pitch = f"  {step}{octave}"
        print(f"стр.{crop['page']} стан {crop['staff']}: {title}{pitch}  {confidence:.0%}")
    write_musicxml(events, destination)
    print(f"Знаков: {len(events)}")
    print(f"Файл для Sibelius: {destination}")
    return events


def main():
    parser = argparse.ArgumentParser(description="Собрать MusicXML для Sibelius из картинок или PDF")
    parser.add_argument("source", type=Path, help="PDF, PNG или папка с PNG по порядку")
    parser.add_argument("-o", "--output", type=Path, default=Path("партия.musicxml"))
    args = parser.parse_args()
    if not args.source.exists():
        raise SystemExit(f"Нет пути: {args.source}")
    if args.source.suffix.lower() == ".pdf":
        engrave_pdf(args.source, args.output)
        return
    paths = sorted(p for p in args.source.glob("*.png") if p.is_file()) if args.source.is_dir() else [args.source]
    if not paths:
        raise SystemExit("Нет PNG.")
    engrave(paths, args.output)


if __name__ == "__main__":
    main()
