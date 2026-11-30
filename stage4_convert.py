"""Рукописи этапа 4а → токены чтения одного стана.

Токены те же, что у PrIMuS (clef.G-L2, note.quarter-S3, digit.3-L4), плюс
несколько новых, без которых партитура не собирается обратно: part, staff,
voice, chord, key.fifths, tuplet. Новые знаки дописываются в конец словаря,
старые номера не переставляются.

MusicXML — и вход датасетов, и файл, который правит Sibelius. Функция
tokens_to_musicxml собирает его из токенов, musicxml_to_tokens читает обратно.
"""

import hashlib
import json
import os
import re
import subprocess
import tempfile
import time
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

from PIL import Image

STEPS = "CDEFGAB"
ANCHOR = {"G": ("G", 4), "F": ("F", 3), "C": ("C", 4)}
SHARP_STEPS = list("FCGDAEB")
FLAT_STEPS = list("BEADGCF")
TYPE_TO_NAME = {
    "maxima": "quadruple_whole",
    "long": "quadruple_whole",
    "breve": "double_whole",
    "whole": "whole",
    "half": "half",
    "quarter": "quarter",
    "eighth": "eighth",
    "16th": "sixteenth",
    "32nd": "thirty_second",
    "64th": "sixty_fourth",
}
NAME_TO_TYPE = {name: kind for kind, name in TYPE_TO_NAME.items() if kind not in ("maxima", "long")}
NAME_TO_TYPE["quadruple_whole"] = "long"
QUARTERS = {
    "quadruple_whole": 16.0,
    "double_whole": 8.0,
    "whole": 4.0,
    "half": 2.0,
    "quarter": 1.0,
    "eighth": 0.5,
    "sixteenth": 0.25,
    "thirty_second": 0.125,
    "sixty_fourth": 0.0625,
}
BEAM_COUNT = {"eighth": 1, "sixteenth": 2, "thirty_second": 3, "sixty_fourth": 4}
BEAM_SIDE = {
    "begin": "Right",
    "continue": "Both",
    "end": "Left",
    "forward hook": "Right",
    "backward hook": "Left",
}
SIDE_TO_BEAM = {"Right": "begin", "Both": "continue", "Left": "end"}
ACC_TOKEN = {
    "sharp": "sharp",
    "flat": "flat",
    "natural": "natural",
    "double-sharp": "double_sharp",
    "sharp-sharp": "double_sharp",
    "flat-flat": "double_flat",
    "double-flat": "double_flat",
}
TOKEN_ALTER = {
    "sharp": 1,
    "flat": -1,
    "natural": 0,
    "double_sharp": 2,
    "double_flat": -2,
}
TOKEN_TO_ACC = {
    "sharp": "sharp",
    "flat": "flat",
    "natural": "natural",
    "double_sharp": "double-sharp",
    "double_flat": "flat-flat",
}
DIVISIONS = 16

KEY_RE = re.compile(r"^key\.fifths\.(-?\d+)$")
CLEF_RE = re.compile(r"^clef\.([GFC])-L(\d+)$")
NOTE_RE = re.compile(
    r"^(note|gracenote|rest)\.(?:beamed(Right|Both|Left)(\d+)|([a-z_]+))-([LS]-?\d+)$"
)
ACC_RE = re.compile(r"^accidental\.([a-z_]+)-([LS]-?\d+)$")
DOT_RE = re.compile(r"^dot-([LS]-?\d+)$")
SLUR_RE = re.compile(r"^slur\.(start|end)-")
DIGIT_RE = re.compile(r"^digit\.(\d+)-")
VOICE_RE = re.compile(r"^voice\.(\d+)$")
STAFF_RE = re.compile(r"^staff\.(\d+)$")
PART_RE = re.compile(r"^part\.(\d+)$")
TUPLET_RE = re.compile(r"^tuplet\.(\d+)$")
METER_RE = re.compile(r"^metersign\.(C/?)-")

HERE = Path(__file__).resolve().parent
SRC = Path(os.environ.get("INKNOTES_STAGE4_SRC", HERE / "data" / "raw" / "stage4"))
OUT = Path(os.environ.get("INKNOTES_STAGE4_DATA", SRC / "prepared"))
# LINDAT, musicorpus_v1.0.zip, sequence=2. Размер и sha256 сняты с этого файла.
MUSICORPUS_URL = (
    "https://lindat.mff.cuni.cz/repository/server/api/core/bitstreams/handle/"
    "20.500.12800/1-6147/musicorpus_v1.0.zip?sequence=2&isAllowed=y"
)
MUSICORPUS_BYTES = 15_096_020_798
MUSICORPUS_SHA256 = "fb511d2e3f57baaf91a67912131263fe6c047f3cffd260cd9a2f1d5d11881da1"
# Hugging Face, debussy-omr-fullpage-lvl, одна страница — folio f3 Berceuse.
FULLPAGE_URL = (
    "https://huggingface.co/datasets/HugoSchtr/debussy-omr-fullpage-lvl/"
    "resolve/main/data/test-00000-of-00001.parquet"
)
FULLPAGE_BYTES = 239_447_626
FULLPAGE_SHA256 = "9593d9515470cc91d593380496bd1729fae4d1fe7e4af67616a8ba71d8a790fe"
BERCEUSE_PAGE_SHA256 = "1a24f5f1a74cf66b4b18679f341a71fec48585f9bd75ada66ac3a21dd366a3ad"
BERCEUSE_PARQUET_NAME = "12148_btv1b10076394j_f3"


def local(tag):
    return tag.rsplit("}", 1)[-1] if isinstance(tag, str) else ""


def kids(element):
    return [child for child in list(element) if isinstance(child.tag, str)]


def child(element, name):
    for item in kids(element):
        if local(item.tag) == name:
            return item
    return None


def every(element, name):
    return [item for item in kids(element) if local(item.tag) == name]


def text_of(element):
    return (element.text or "").strip() if element is not None else ""


def diatonic(step, octave):
    return octave * 7 + STEPS.index(step)


def position_index(step, octave, sign, line):
    anchor_step, anchor_octave = ANCHOR[sign]
    return diatonic(step, octave) - diatonic(anchor_step, anchor_octave) + (line - 1) * 2


def index_to_name(index):
    kind = "L" if index % 2 == 0 else "S"
    number = index // 2 + 1
    return f"{kind}{number}"


def name_to_index(name):
    number = int(name[1:])
    base = 2 * (number - 1)
    if name[0] == "S":
        return base + 1
    if name[0] != "L":
        raise ValueError(name)
    return base


def pitch_of(index, sign, line):
    anchor_step, anchor_octave = ANCHOR[sign]
    value = index - (line - 1) * 2 + diatonic(anchor_step, anchor_octave)
    return STEPS[value % 7], value // 7


def dot_name(index):
    if index % 2 == 0:
        return index_to_name(index + 1)
    return index_to_name(index)


def signature_alter(fifths, step):
    if fifths > 0 and step in SHARP_STEPS[:fifths]:
        return 1
    if fifths < 0 and step in FLAT_STEPS[: -fifths]:
        return -1
    return 0


def signature_tokens(sign, line, fifths):
    if not fifths:
        return []
    steps = SHARP_STEPS if fifths > 0 else FLAT_STEPS
    kind = "sharp" if fifths > 0 else "flat"
    tokens = []
    for step in steps[: abs(fifths)]:
        placed = None
        for octave in range(0, 9):
            index = position_index(step, octave, sign, line)
            if 0 <= index <= 8:
                rank = (abs(index - 4), -octave)
                if placed is None or rank < placed[0]:
                    placed = (rank, index)
        index = placed[1] if placed else position_index(step, 4, sign, line)
        tokens.append(f"accidental.{kind}-{index_to_name(index)}")
    return tokens


def check_positions():
    """G4 на второй линейке скрипичного ключа и обратно. Так же бас и альт."""
    if position_index("G", 4, "G", 2) != 2 or index_to_name(2) != "L2":
        raise SystemExit("G4 должен сидеть на L2")
    if position_index("E", 4, "G", 2) != 0 or index_to_name(0) != "L1":
        raise SystemExit("E4 должен сидеть на L1")
    if position_index("C", 5, "G", 2) != 5 or index_to_name(5) != "S3":
        raise SystemExit("C5 должен сидеть на S3")
    if pitch_of(2, "G", 2) != ("G", 4):
        raise SystemExit("L2 скрипичного ключа не вернулась в G4")
    if pitch_of(name_to_index("S0"), "G", 2) != pitch_of(-1, "G", 2):
        raise SystemExit("S0 и индекс -1 разошлись")
    if index_to_name(-1) != "S0" or index_to_name(-2) != "L0" or index_to_name(-3) != "S-1":
        raise SystemExit("отрицательные позиции не как в PrIMuS")
    if position_index("F", 3, "F", 4) != 6:
        raise SystemExit("F3 должен сидеть на 4-й линейке басового ключа")
    if position_index("C", 4, "C", 3) != 4:
        raise SystemExit("C4 должен сидеть на 3-й линейке альтового ключа")
    if name_to_index(index_to_name(-4)) != -4:
        raise SystemExit("позиция не обратима")


def _duration_name(quarters):
    best = None
    for name, base in QUARTERS.items():
        for dots in range(3):
            length = base * (2 - 2 ** (-dots)) if dots else base
            error = abs(length - quarters)
            if best is None or error < best[0]:
                best = (error, name, dots)
    if best and best[0] < 0.05:
        return best[1], best[2]
    return "quarter", 0


def _bar_quarters(time_sig, duration, divisions):
    if time_sig:
        beats, beat_type = time_sig
        if beat_type:
            return beats * 4.0 / beat_type
    if divisions and duration:
        return duration / float(divisions)
    return None


def _measure_rest_name(quarters):
    """Тактовая пауза на бумаге — целая, а бревис только если такт не короче бревиса.

    В 2/2, 4/4, 3/4, 6/8 и более коротких размерах рисуют целую паузу,
    даже когда такт звучит иначе. Бревис — для 4/2 и более длинных тактов.
    """
    if quarters is not None and quarters >= 7.5:
        return "double_whole"
    return "whole"


def _parse_note(element, divisions=None, time_sig=None):
    if child(element, "unpitched") is not None or (
        child(element, "pitch") is None and child(element, "rest") is None
    ):
        return None
    grace = child(element, "grace") is not None
    chord = child(element, "chord") is not None
    rest_el = child(element, "rest")
    staff_el = child(element, "staff")
    voice_el = child(element, "voice")
    staff = int(text_of(staff_el)) if text_of(staff_el).isdigit() else 1
    voice = int(text_of(voice_el)) if text_of(voice_el).isdigit() else 1
    type_name = text_of(child(element, "type"))
    explicit_dots = len(every(element, "dot"))
    duration_el = child(element, "duration")
    duration = int(text_of(duration_el)) if text_of(duration_el).lstrip("-").isdigit() else 0
    measure_rest = rest_el is not None and rest_el.attrib.get("measure") == "yes"
    if type_name in TYPE_TO_NAME:
        dur = TYPE_TO_NAME[type_name]
        dots = explicit_dots
    elif measure_rest:
        # Без <type> старый код подставлял четверть. Это знак целой паузы.
        dur = _measure_rest_name(_bar_quarters(time_sig, duration, divisions))
        dots = 0
    elif divisions and duration:
        dur, inferred = _duration_name(duration / float(divisions))
        dots = explicit_dots or inferred
    else:
        dur, inferred = _duration_name(1.0)
        dots = inferred
    step = None
    octave = None
    alter = 0
    if rest_el is None:
        pitch = child(element, "pitch")
        step = text_of(child(pitch, "step")) or "C"
        octave = int(text_of(child(pitch, "octave")) or "4")
        alter_text = text_of(child(pitch, "alter"))
        if alter_text:
            alter = int(round(float(alter_text)))
    else:
        step_el = child(rest_el, "display-step")
        octave_el = child(rest_el, "display-octave")
        if step_el is not None and octave_el is not None and text_of(octave_el).lstrip("-").isdigit():
            step = text_of(step_el)
            octave = int(text_of(octave_el))
    printed = ACC_TOKEN.get(text_of(child(element, "accidental")))
    beam = None
    beam_els = every(element, "beam")
    if beam_els and dur in BEAM_COUNT:
        primary = None
        for item in beam_els:
            if item.attrib.get("number", "1") == "1":
                primary = text_of(item)
        side = BEAM_SIDE.get(primary or text_of(beam_els[0]))
        if side:
            beam = (side, BEAM_COUNT[dur])
    slur_start = False
    slur_end = False
    notations = child(element, "notations")
    if notations is not None:
        for slur in every(notations, "slur"):
            if slur.attrib.get("type") == "start":
                slur_start = True
            elif slur.attrib.get("type") == "stop":
                slur_end = True
    tuplet = None
    modified = child(element, "time-modification")
    if modified is not None and text_of(child(modified, "actual-notes")).isdigit():
        tuplet = int(text_of(child(modified, "actual-notes")))
    return {
        "grace": grace,
        "chord": chord,
        "rest": rest_el is not None,
        "measure_rest": measure_rest,
        "staff": staff,
        "voice": voice,
        "dur": dur,
        "dots": dots,
        "duration": duration,
        "step": step,
        "octave": octave,
        "alter": alter,
        "printed": printed,
        "beam": beam,
        "slur_start": slur_start,
        "slur_end": slur_end,
        "tuplet": tuplet,
    }


def load_score(path):
    """Список партий. В такте — ключи, знаки, доли и ноты по станам."""
    return _parts_from_root(ET.parse(path).getroot())


def _parts_from_root(root):
    parts = []
    for part_el in kids(root):
        if local(part_el.tag) != "part":
            continue
        clefs = {}
        fifths = None
        time_sig = None
        meter = None
        declared = 1
        divisions = None
        measures = []
        for measure_el in kids(part_el):
            if local(measure_el.tag) != "measure":
                continue
            measure = {
                "clefs": {},
                "fifths": None,
                "time": None,
                "meter": None,
                "notes": [],
            }
            onset = 0
            last_duration = 0
            order = 0
            for item in kids(measure_el):
                name = local(item.tag)
                if name == "attributes":
                    divisions_text = text_of(child(item, "divisions"))
                    divisions = int(divisions_text) if divisions_text.isdigit() else None
                    staves_text = text_of(child(item, "staves"))
                    if staves_text.isdigit():
                        declared = max(declared, int(staves_text))
                    key_el = child(item, "key")
                    if key_el is not None and text_of(child(key_el, "fifths")).lstrip("-").isdigit():
                        fifths = int(text_of(child(key_el, "fifths")))
                        measure["fifths"] = fifths
                    time_el = child(item, "time")
                    if time_el is not None:
                        beats = text_of(child(time_el, "beats"))
                        beat_type = text_of(child(time_el, "beat-type"))
                        symbol = text_of(child(time_el, "symbol"))
                        if symbol == "common":
                            meter = "C"
                            time_sig = (4, 4)
                            measure["meter"] = "C"
                            measure["time"] = time_sig
                        elif symbol in ("cut", "alla-breve"):
                            meter = "C/"
                            time_sig = (2, 2)
                            measure["meter"] = "C/"
                            measure["time"] = time_sig
                        elif beats.isdigit() and beat_type.isdigit():
                            meter = None
                            time_sig = (int(beats), int(beat_type))
                            measure["meter"] = None
                            measure["time"] = time_sig
                    for clef_el in every(item, "clef"):
                        sign = text_of(child(clef_el, "sign"))
                        line_text = text_of(child(clef_el, "line"))
                        number = clef_el.attrib.get("number", "1")
                        if sign in ANCHOR and line_text.isdigit() and number.isdigit():
                            clefs[int(number)] = (sign, int(line_text))
                            measure["clefs"][int(number)] = (sign, int(line_text))
                    measure["_divisions"] = divisions
                elif name == "note":
                    parsed = _parse_note(item, divisions, time_sig)
                    if parsed is None:
                        continue
                    if parsed["chord"]:
                        note_onset = onset - last_duration
                    else:
                        note_onset = onset
                        if not parsed["grace"]:
                            last_duration = parsed["duration"]
                            onset += parsed["duration"]
                    parsed["onset"] = note_onset
                    parsed["order"] = order
                    order += 1
                    measure["notes"].append(parsed)
                elif name == "backup":
                    shift = text_of(child(item, "duration"))
                    if shift.lstrip("-").isdigit():
                        onset -= int(shift)
                elif name == "forward":
                    shift = text_of(child(item, "duration"))
                    if shift.isdigit():
                        onset += int(shift)
            measures.append(measure)
        parts.append({"clefs": clefs, "measures": measures, "staves": declared})
    return _fold_parts(parts)


def _fold_parts(parts):
    """Несколько партий по одному стану — это станы одной системы.

    Verovio и music21 отдают фортепиано двумя партиями. Для эталона это
    снова один инструмент и номера станов, такт к такту.
    """
    if len(parts) < 2:
        return parts
    for part in parts:
        for measure in part["measures"]:
            if any(note["staff"] != 1 for note in measure["notes"]):
                return parts
    folded = {"clefs": {}, "measures": [], "staves": len(parts)}
    length = max(len(part["measures"]) for part in parts)
    for index in range(length):
        measure = {"clefs": {}, "fifths": None, "time": None, "meter": None, "notes": []}
        for staff, part in enumerate(parts, start=1):
            if index >= len(part["measures"]):
                continue
            source = part["measures"][index]
            if staff == 1:
                measure["fifths"] = source["fifths"]
                measure["time"] = source["time"]
                measure["meter"] = source["meter"]
            if 1 in source["clefs"]:
                measure["clefs"][staff] = source["clefs"][1]
            for note in source["notes"]:
                copied = dict(note)
                copied["staff"] = staff
                measure["notes"].append(copied)
        folded["measures"].append(measure)
    return [folded]


def _staff_numbers(part):
    found = set()
    for measure in part["measures"]:
        found.update(measure["clefs"])
        for note in measure["notes"]:
            found.add(note["staff"])
    count = max([part["staves"], *found, 1])
    return list(range(1, count + 1))


def _default_clef(staff):
    if staff == 2:
        return ("F", 4)
    if staff >= 3:
        return ("C", 3)
    return ("G", 2)


def _emit_note(note, sign, line):
    if note["rest"]:
        if note["step"] and note["octave"] is not None:
            index = position_index(note["step"], note["octave"], sign, line)
        elif note.get("measure_rest") and note["dur"] in ("whole", "double_whole", "quadruple_whole"):
            # Целая тактовая пауза висит на 4-й линейке, не на середине стана.
            index = name_to_index("L4")
        else:
            index = 4
    else:
        index = position_index(note["step"], note["octave"], sign, line)
    pos = index_to_name(index)
    tokens = []
    if note["slur_end"]:
        tokens.append(f"slur.end-{pos}")
    if note["printed"]:
        tokens.append(f"accidental.{note['printed']}-{pos}")
    if note["tuplet"]:
        tokens.append(f"tuplet.{note['tuplet']}")
    if note["chord"]:
        tokens.append("chord")
    if note["rest"]:
        tokens.append(f"rest.{note['dur']}-{pos}")
    elif note["grace"]:
        tokens.append(f"gracenote.{note['dur']}-{pos}")
    elif note["beam"]:
        side, count = note["beam"]
        tokens.append(f"note.beamed{side}{count}-{pos}")
    else:
        tokens.append(f"note.{note['dur']}-{pos}")
    dot = dot_name(index)
    tokens.extend(f"dot-{dot}" for _ in range(note["dots"]))
    if note["slur_start"]:
        tokens.append(f"slur.start-{pos}")
    return tokens


def _measure_prefix(measure, staff, sign, line, with_key):
    tokens = []
    if staff in measure["clefs"]:
        clef_sign, clef_line = measure["clefs"][staff]
        tokens.append(f"clef.{clef_sign}-L{clef_line}")
        sign, line = clef_sign, clef_line
    if with_key and measure["fifths"] is not None:
        tokens.append(f"key.fifths.{measure['fifths']}")
        tokens.extend(signature_tokens(sign, line, measure["fifths"]))
    if with_key and measure["meter"] == "C":
        tokens.append("metersign.C-L3")
    elif with_key and measure["meter"] == "C/":
        tokens.append("metersign.C/-L3")
    elif with_key and measure["time"]:
        beats, beat_type = measure["time"]
        tokens.append(f"digit.{beats}-L4")
        tokens.append(f"digit.{beat_type}-L2")
    return tokens, sign, line


def _voices(notes):
    grouped = {}
    for note in notes:
        grouped.setdefault(note["voice"], []).append(note)
    ordered = []
    for voice in sorted(grouped):
        grouped[voice].sort(key=lambda item: (item["onset"], item["order"]))
        ordered.append((voice, grouped[voice]))
    return ordered


def tokens_from_parts(parts, only=None):
    """only=(номер партии с 1, номер стана) оставляет один стан для картинки."""
    tokens = []
    multiple_parts = len(parts) > 1 and only is None
    for part_index, part in enumerate(parts, start=1):
        if only is not None and part_index != only[0]:
            continue
        staves = _staff_numbers(part)
        if only is not None:
            staves = [only[1]]
        multi_staff = len(_staff_numbers(part)) > 1 and only is None
        if multiple_parts:
            tokens.append(f"part.{part_index}")
        carried = {staff: _default_clef(staff) for staff in staves}
        for measure in part["measures"]:
            first = staves[0]
            for staff in staves:
                sign, line = carried.get(staff, _default_clef(staff))
                if multi_staff:
                    tokens.append(f"staff.{staff}")
                prefix, sign, line = _measure_prefix(measure, staff, sign, line, staff == first or only is not None)
                carried[staff] = (sign, line)
                tokens.extend(prefix)
                notes = [note for note in measure["notes"] if note["staff"] == staff]
                voices = _voices(notes)
                for voice, voice_notes in voices:
                    if len(voices) > 1:
                        tokens.append(f"voice.{voice}")
                    for note in voice_notes:
                        tokens.extend(_emit_note(note, sign, line))
            if any(measure["notes"]) or measure["clefs"] or measure["time"] or measure["fifths"] is not None:
                tokens.append("barline-L1")
    return tokens


def musicxml_to_tokens(path):
    return tokens_from_parts(load_score(path))


def staff_streams(path):
    """(партия, стан, токены) для каждой пары, которая реально звучит."""
    parts = load_score(path)
    streams = []
    for part_index, part in enumerate(parts, start=1):
        for staff in _staff_numbers(part):
            notes = [note for measure in part["measures"] for note in measure["notes"] if note["staff"] == staff]
            if not notes and staff not in part["clefs"] and staff > part["staves"]:
                continue
            if not notes:
                continue
            streams.append((part_index, staff, tokens_from_parts(parts, only=(part_index, staff))))
    return streams


def _new_measure():
    return {"clefs": {}, "fifths": None, "time": None, "meter": None, "voices": {}}


def _new_part():
    return {"measures": []}


def compile_tokens(tokens):
    """Токены → партии и такты. Обратная сторона tokens_from_parts."""
    parts = []
    part = None
    measure = None
    staff = 1
    voice = 1
    skip_acc = 0
    beats = None
    time_slots = 0
    pending_acc = None
    pending_tuplet = None
    pending_chord = False
    pending_slur_end = False

    def ensure_part():
        nonlocal part
        if part is None:
            part = _new_part()
            parts.append(part)
        return part

    def ensure_measure():
        nonlocal measure, time_slots, beats, voice
        if measure is None:
            measure = _new_measure()
            time_slots = 0
            beats = None
            voice = 1
        return measure

    def close_measure():
        nonlocal measure, staff
        if measure is None:
            measure = _new_measure()
        ensure_part()["measures"].append(measure)
        measure = None

    def add_note(kind, dur, pos, beam):
        nonlocal pending_acc, pending_tuplet, pending_chord, pending_slur_end
        current = ensure_measure()
        note = {
            "grace": kind == "gracenote",
            "chord": pending_chord,
            "rest": kind == "rest",
            "dur": dur,
            "dots": 0,
            "beam": beam,
            "pos": pos,
            "accidental": pending_acc,
            "slur_start": False,
            "slur_end": pending_slur_end,
            "tuplet": pending_tuplet,
            "staff": staff,
            "voice": voice,
        }
        pending_acc = None
        pending_tuplet = None
        pending_chord = False
        pending_slur_end = False
        current["voices"].setdefault((staff, voice), []).append(note)
        return note

    last_note = None
    for token in tokens:
        if skip_acc and token.startswith("accidental."):
            skip_acc -= 1
            continue
        skip_acc = 0
        part_match = PART_RE.match(token)
        staff_match = STAFF_RE.match(token)
        voice_match = VOICE_RE.match(token)
        clef_match = CLEF_RE.match(token)
        key_match = KEY_RE.match(token)
        digit_match = DIGIT_RE.match(token)
        meter_match = METER_RE.match(token)
        note_match = NOTE_RE.match(token)
        acc_match = ACC_RE.match(token)
        slur_match = SLUR_RE.match(token)
        tuplet_match = TUPLET_RE.match(token)
        if part_match:
            if part is not None and part["measures"]:
                if measure is not None:
                    close_measure()
                part = _new_part()
                parts.append(part)
            else:
                ensure_part()
            staff = 1
            voice = 1
            last_note = None
            continue
        if token == "barline-L1" or token.startswith("barline"):
            close_measure()
            last_note = None
            continue
        if staff_match:
            staff = int(staff_match.group(1))
            voice = 1
            ensure_measure()
            continue
        if voice_match:
            voice = int(voice_match.group(1))
            ensure_measure()
            continue
        if clef_match:
            ensure_measure()["clefs"][staff] = (clef_match.group(1), int(clef_match.group(2)))
            continue
        if key_match:
            fifths = int(key_match.group(1))
            ensure_measure()["fifths"] = fifths
            skip_acc = abs(fifths)
            continue
        if meter_match:
            symbol = meter_match.group(1)
            current = ensure_measure()
            if symbol == "C/":
                current["meter"] = "C/"
                current["time"] = (2, 2)
            else:
                current["meter"] = "C"
                current["time"] = (4, 4)
            continue
        if digit_match and time_slots < 2:
            current = ensure_measure()
            if not any(current["voices"]):
                if time_slots == 0:
                    beats = int(digit_match.group(1))
                else:
                    current["time"] = (beats, int(digit_match.group(1)))
                time_slots += 1
                continue
        if acc_match:
            pending_acc = acc_match.group(1)
            continue
        if slur_match:
            if slur_match.group(1) == "start" and last_note is not None:
                last_note["slur_start"] = True
            elif slur_match.group(1) == "end":
                pending_slur_end = True
            continue
        if token == "chord":
            pending_chord = True
            continue
        if tuplet_match:
            pending_tuplet = int(tuplet_match.group(1))
            continue
        if DOT_RE.match(token) and last_note is not None:
            last_note["dots"] += 1
            continue
        if note_match:
            kind = note_match.group(1)
            if note_match.group(2):
                beam = (note_match.group(2), int(note_match.group(3)))
                dur = {1: "eighth", 2: "sixteenth", 3: "thirty_second", 4: "sixty_fourth"}.get(
                    int(note_match.group(3)), "eighth"
                )
            else:
                beam = None
                dur = note_match.group(4)
            last_note = add_note(kind, dur, note_match.group(5), beam)
    if measure is not None and (measure["voices"] or measure["clefs"] or measure["time"] or measure["fifths"] is not None):
        close_measure()
    return parts


def _divisions_of(note):
    base = QUARTERS.get(note["dur"], 1.0)
    length = base
    extra = base
    for _ in range(note["dots"]):
        extra /= 2
        length += extra
    if note["tuplet"]:
        normal = 2 if note["tuplet"] != 5 else 4
        if note["tuplet"] == 6:
            normal = 4
        length *= normal / note["tuplet"]
    return max(1, int(round(length * DIVISIONS)))


def tokens_to_musicxml(tokens, dest):
    """Собрать MusicXML, который открывает Sibelius."""
    parts = compile_tokens(tokens)
    if not parts:
        parts = [_new_part()]
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<score-partwise version="3.1">',
        "  <part-list>",
    ]
    for index in range(1, len(parts) + 1):
        lines.append(f'    <score-part id="P{index}"><part-name>Part {index}</part-name></score-part>')
    lines.append("  </part-list>")
    for index, part in enumerate(parts, start=1):
        staves = 1
        for measure in part["measures"]:
            staves = max(staves, max(measure["clefs"] or {1}))
            for staff, _voice in measure["voices"]:
                staves = max(staves, staff)
        carried_clef = {staff: _default_clef(staff) for staff in range(1, staves + 1)}
        carried_fifths = 0
        lines.append(f'  <part id="P{index}">')
        for number, measure in enumerate(part["measures"], start=1):
            lines.append(f'    <measure number="{number}">')
            carried_clef.update(measure["clefs"])
            if measure["fifths"] is not None:
                carried_fifths = measure["fifths"]
            # В файл попадает только то, что было в токенах этого такта.
            # Иначе разбор добавит лишний ключ и круговой прогон разойдётся.
            if number == 1 or measure["clefs"] or measure["fifths"] is not None or measure["time"]:
                lines.append("      <attributes>")
                lines.append(f"        <divisions>{DIVISIONS}</divisions>")
                if number == 1 and staves > 1:
                    lines.append(f"        <staves>{staves}</staves>")
                if measure["fifths"] is not None:
                    lines.append("        <key>")
                    lines.append(f"          <fifths>{carried_fifths}</fifths>")
                    lines.append("        </key>")
                if measure["time"]:
                    beats, beat_type = measure["time"]
                    lines.append("        <time>")
                    lines.append(f"          <beats>{beats}</beats>")
                    lines.append(f"          <beat-type>{beat_type}</beat-type>")
                    if measure["meter"] == "C":
                        lines.append("          <symbol>common</symbol>")
                    elif measure["meter"] == "C/":
                        lines.append("          <symbol>cut</symbol>")
                    lines.append("        </time>")
                for staff in sorted(measure["clefs"]):
                    sign, line_no = measure["clefs"][staff]
                    number_attr = f' number="{staff}"' if staves > 1 else ""
                    lines.append(f"        <clef{number_attr}>")
                    lines.append(f"          <sign>{sign}</sign>")
                    lines.append(f"          <line>{line_no}</line>")
                    lines.append("        </clef>")
                lines.append("      </attributes>")
            carry = {}
            cursor = 0
            groups = sorted(measure["voices"])
            for group_index, (staff, voice) in enumerate(groups):
                if group_index:
                    lines.append("      <backup>")
                    lines.append(f"        <duration>{cursor}</duration>")
                    lines.append("      </backup>")
                    cursor = 0
                sign, line_no = carried_clef[staff]
                for note in measure["voices"][(staff, voice)]:
                    step, octave = pitch_of(name_to_index(note["pos"]), sign, line_no)
                    default = signature_alter(carried_fifths, step)
                    alter_key = (staff, step, octave)
                    if note["accidental"] in TOKEN_ALTER:
                        alter = TOKEN_ALTER[note["accidental"]]
                        carry[alter_key] = alter
                    elif alter_key in carry:
                        alter = carry[alter_key]
                    else:
                        alter = default
                    duration = _divisions_of(note)
                    lines.append("      <note>")
                    if note["grace"]:
                        lines.append("        <grace/>")
                    if note["chord"]:
                        lines.append("        <chord/>")
                    if note["rest"]:
                        rest_step, rest_octave = step, octave
                        lines.append("        <rest>")
                        lines.append(f"          <display-step>{rest_step}</display-step>")
                        lines.append(f"          <display-octave>{rest_octave}</display-octave>")
                        lines.append("        </rest>")
                    else:
                        lines.append("        <pitch>")
                        lines.append(f"          <step>{step}</step>")
                        if alter:
                            lines.append(f"          <alter>{alter}</alter>")
                        lines.append(f"          <octave>{octave}</octave>")
                        lines.append("        </pitch>")
                    if not note["grace"]:
                        lines.append(f"        <duration>{duration}</duration>")
                    lines.append(f"        <voice>{voice}</voice>")
                    type_name = NAME_TO_TYPE.get(note["dur"], "quarter")
                    lines.append(f"        <type>{type_name}</type>")
                    for _ in range(note["dots"]):
                        lines.append("        <dot/>")
                    if note["accidental"] in TOKEN_TO_ACC and not note["rest"]:
                        lines.append(f"        <accidental>{TOKEN_TO_ACC[note['accidental']]}</accidental>")
                    if note["tuplet"]:
                        normal = 4 if note["tuplet"] in (5, 6) else 2
                        lines.append("        <time-modification>")
                        lines.append(f"          <actual-notes>{note['tuplet']}</actual-notes>")
                        lines.append(f"          <normal-notes>{normal}</normal-notes>")
                        lines.append("        </time-modification>")
                    if staves > 1:
                        lines.append(f"        <staff>{staff}</staff>")
                    if note["beam"]:
                        side, count = note["beam"]
                        for beam_no in range(1, count + 1):
                            lines.append(
                                f'        <beam number="{beam_no}">{SIDE_TO_BEAM[side]}</beam>'
                            )
                    if note["slur_start"] or note["slur_end"]:
                        lines.append("        <notations>")
                        if note["slur_start"]:
                            lines.append('          <slur type="start" number="1"/>')
                        if note["slur_end"]:
                            lines.append('          <slur type="stop" number="1"/>')
                        lines.append("        </notations>")
                    lines.append("      </note>")
                    if not note["grace"] and not note["chord"]:
                        cursor += duration
            lines.append("    </measure>")
        lines.append("  </part>")
    lines.append("</score-partwise>")
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return dest


def note_facts(tokens):
    """Звучащие ноты: партия, стан, шаг, альтерация, октава, длительность, точки."""
    facts = []
    fifths = 0
    clefs = {}
    for part_index, part in enumerate(compile_tokens(tokens), start=1):
        for measure in part["measures"]:
            for staff, clef in measure["clefs"].items():
                clefs[staff] = clef
            if measure["fifths"] is not None:
                fifths = measure["fifths"]
            carry = {}
            for (staff, _voice), notes in sorted(measure["voices"].items()):
                sign, line_no = clefs.get(staff, _default_clef(staff))
                for note in notes:
                    if note["rest"]:
                        continue
                    step, octave = pitch_of(name_to_index(note["pos"]), sign, line_no)
                    alter_key = (staff, step, octave)
                    if note["accidental"] in TOKEN_ALTER:
                        alter = TOKEN_ALTER[note["accidental"]]
                        carry[alter_key] = alter
                    elif alter_key in carry:
                        alter = carry[alter_key]
                    else:
                        alter = signature_alter(fifths, step)
                    facts.append(
                        (part_index, staff, step, alter, octave, note["dur"], note["dots"], bool(note["grace"]))
                    )
    return facts


def hash_split(key):
    slot = int(hashlib.md5(key.encode("utf-8")).hexdigest()[:8], 16) % 10
    if slot == 0:
        return "test"
    if slot == 1:
        return "val"
    return "train"


def _rel(path):
    path = Path(path).resolve()
    try:
        return str(path.relative_to(OUT.resolve()))
    except ValueError:
        return str(path)


def _row(sample_id, image, tokens, split, corpus, document):
    return {
        "id": sample_id,
        "image": _rel(image),
        "tokens": tokens,
        "split": split,
        "corpus": corpus,
        "document": document,
    }


def _baro_tokens(path):
    notes = {
        "wholeNote": "whole",
        "halfNote": "half",
        "quarterNote": "quarter",
        "8thNote": "eighth",
        "16thNote": "sixteenth",
        "32thNote": "thirty_second",
        "64thNote": "sixty_fourth",
    }
    grace = {"8thNote_grace": "eighth", "16thNote_grace": "sixteenth", "32thNote_grace": "thirty_second"}
    rests = {
        "restWhole": "whole",
        "restHalf": "half",
        "half_rest": "half",
        "restQuarter": "quarter",
        "rest8th": "eighth",
        "rest16th": "sixteenth",
        "rest32th": "thirty_second",
    }
    clefs = {"gClef": "clef.G-L2", "fClef": "clef.F-L4", "cClef": "clef.C-L3"}
    accidentals = {
        "accidentalSharp": "sharp",
        "accidentalFlat": "flat",
        "accidentalNatural": "natural",
        "accidentalDoubleSharp": "double_sharp",
    }
    tokens = []
    last_pos = "L3"
    for raw in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        if "\t" not in raw:
            continue
        name, pos = raw.split("\t", 1)
        pos = pos.strip() or "noNote"
        if name in clefs:
            token = clefs[name] if pos == "noNote" else f"clef.{clefs[name][5]}-{pos}"
            if pos != "noNote" and name == "gClef":
                token = f"clef.G-{pos}"
            elif pos != "noNote" and name == "fClef":
                token = f"clef.F-{pos}"
            elif pos != "noNote" and name == "cClef":
                token = f"clef.C-{pos}"
            tokens.append(token)
            continue
        if name in notes or name in grace:
            where = pos if pos != "noNote" else "S3"
            last_pos = where
            dur = notes.get(name) or grace[name]
            kind = "gracenote" if name in grace else "note"
            tokens.append(f"{kind}.{dur}-{where}")
            continue
        if name in rests:
            where = pos if pos != "noNote" else "L3"
            last_pos = where
            tokens.append(f"rest.{rests[name]}-{where}")
            continue
        if name in accidentals:
            where = pos if pos != "noNote" else last_pos
            tokens.append(f"accidental.{accidentals[name]}-{where}")
            continue
        if name in ("barlineSingle", "repeat"):
            tokens.append("barline-L1")
            continue
        if name == "dot":
            where = last_pos
            if where.startswith("L"):
                where = dot_name(name_to_index(where))
            elif where == "noNote":
                where = "S3"
            tokens.append(f"dot-{where}")
            continue
        if name in ("startSlur", "endSlur"):
            side = "start" if name == "startSlur" else "end"
            where = last_pos if last_pos != "noNote" else "L3"
            tokens.append(f"slur.{side}-{where}")
            continue
        if name.startswith("timeSig") and name[7:].isdigit():
            tokens.append(f"digit.{name[7:]}-L4")
    return tokens


def _llinas_tokens(body):
    tokens = []
    pending_stem = False
    last_index = 4
    pieces = [piece for piece in body.split("~") if piece and piece != "epsilon"]
    index = 0
    while index < len(pieces):
        name, pos = pieces[index].split(".", 1)
        if name in ("steamQuarterHalfDown", "steamQuarterHalfUp"):
            pending_stem = True
            index += 1
            continue
        if name.startswith("beam"):
            index += 1
            continue
        if name in ("noteheadBlack", "noteheadHalf", "noteheadWhole"):
            dur = {"noteheadBlack": "quarter", "noteheadHalf": "half", "noteheadWhole": "whole"}[name]
            where = pos if pos != "noNote" else "S3"
            consumed = 1
            if index + 1 < len(pieces):
                nxt, _nxt_pos = pieces[index + 1].split(".", 1)
                flags = {
                    "flag8thUp": "eighth",
                    "flag8thDown": "eighth",
                    "flag16thUp": "sixteenth",
                    "flag16thDown": "sixteenth",
                    "flag32ndUp": "thirty_second",
                    "flag32ndDown": "thirty_second",
                }
                if nxt in flags:
                    dur = flags[nxt]
                    consumed = 2
                elif nxt in ("steamQuarterHalfDown", "steamQuarterHalfUp"):
                    consumed = 2
            if pending_stem:
                pending_stem = False
            last_index = name_to_index(where)
            tokens.append(f"note.{dur}-{where}")
            index += consumed
            continue
        if name in ("sharp", "flat", "natural"):
            where = pos if pos != "noNote" else "S3"
            tokens.append(f"accidental.{name}-{where}")
        elif name in ("C-Clef", "G-Clef", "F-Clef"):
            sign = name[0]
            where = pos if pos != "noNote" else {"C": "L3", "G": "L2", "F": "L4"}[sign]
            if not where.startswith("L"):
                where = {"C": "L3", "G": "L2", "F": "L4"}[sign]
            tokens.append(f"clef.{sign}-{where}")
        elif name in ("barline_light", "barline_light-light"):
            tokens.append("barline-L1")
        elif name in ("quarterRest", "halfRest", "eighthRest", "32thRest", "wholeRest"):
            dur = {
                "quarterRest": "quarter",
                "halfRest": "half",
                "eighthRest": "eighth",
                "32thRest": "thirty_second",
                "wholeRest": "whole",
            }[name]
            where = pos if pos != "noNote" else "L3"
            last_index = name_to_index(where) if re.match(r"[LS]-?\d+", where) else 4
            tokens.append(f"rest.{dur}-{where}")
        elif name == "dot":
            tokens.append(f"dot-{dot_name(last_index)}")
        elif name in ("startSlur", "endSlur"):
            side = "start" if name == "startSlur" else "end"
            tokens.append(f"slur.{side}-{index_to_name(last_index)}")
        elif name.startswith("mmrSymbol_") and name.rsplit("_", 1)[-1].isdigit():
            tokens.append(f"digit.{name.rsplit('_', 1)[-1]}-L4")
        elif name == "timeSig_common":
            tokens.append("metersign.C-L3")
        index += 1
    return tokens


def _collapse_documents(rows):
    """Рукопись не может лежать и в учёбе, и в отложенном тесте."""
    by_doc = {}
    for row in rows:
        by_doc.setdefault((row["corpus"], row["document"]), set()).add(row["split"])
    forced = {}
    for key, splits in by_doc.items():
        if "test" in splits and splits != {"test"}:
            forced[key] = "test"
        elif "val" in splits and "train" in splits:
            forced[key] = "val"
    if not forced:
        return rows
    rewritten = []
    for row in rows:
        split = forced.get((row["corpus"], row["document"]), row["split"])
        if split != row["split"]:
            row = dict(row)
            row["split"] = split
        rewritten.append(row)
    return rewritten


def _assert_no_leak(rows):
    seen = {}
    for row in rows:
        key = (row["corpus"], row["document"])
        seen.setdefault(key, set()).add(row["split"])
    leaked = [key for key, splits in seen.items() if len(splits) > 1]
    if leaked:
        raise SystemExit(f"рукопись попала в две части: {leaked[:5]}")


def _sha256_file(path):
    digest = hashlib.sha256()
    total = path.stat().st_size
    seen = 0
    mark = 512 * 1024 * 1024
    with path.open("rb") as handle:
        while True:
            block = handle.read(8 * 1024 * 1024)
            if not block:
                break
            digest.update(block)
            seen += len(block)
            if seen >= mark or seen == total:
                print(f"  сумма {path.name}: {seen / total:.0%}", flush=True)
                while mark <= seen:
                    mark += 512 * 1024 * 1024
    return digest.hexdigest()


def _sidecar(path):
    return path.with_name(path.name + ".sha256")


def _note_progress(phase, detail):
    heartbeat = os.environ.get("INKNOTES_HEARTBEAT")
    if not heartbeat:
        return
    payload = {
        "phase": phase,
        "detail": detail,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "pid": os.getpid(),
    }
    dest = Path(heartbeat)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(dest)


def _curl_bin():
    return "curl.exe" if os.name == "nt" else "curl"


def _range_supported(url):
    """True only when the server answers a 16-byte range with 16 bytes.

    LINDAT answers the MusiCorpus zip with HTTP 200 and the whole 14 GB file.
    curl --max-filesize then exits 63 at once, and a resume must not append
    that body onto a partial file.
    """
    probe = Path(tempfile.gettempdir()) / "inknotes-range-probe.bin"
    if probe.is_file():
        probe.unlink()
    proc = subprocess.run(
        [
            _curl_bin(), "-L", "--max-filesize", "64", "--max-time", "25",
            "-A", "InkNotes/stage4", "-r", "0-15", "-o", str(probe), url,
        ],
        capture_output=True,
    )
    size = probe.stat().st_size if probe.is_file() else 0
    if probe.is_file():
        probe.unlink()
    return proc.returncode == 0 and size == 16


def _accept_download(path, expected_size, expected_sha256):
    if not path.is_file():
        return False
    size = path.stat().st_size
    if expected_size is None:
        return size > 1000
    if size != expected_size:
        print(f"{path.name}: размер {size}, ожидался {expected_size}", flush=True)
        return False
    if not expected_sha256:
        return True
    side = _sidecar(path)
    if side.is_file() and side.read_text(encoding="utf-8").strip() == expected_sha256:
        print(f"{path.name}: размер {size} и сохранённая сумма совпали", flush=True)
        return True
    print(f"считаю sha256 {path.name}", flush=True)
    got = _sha256_file(path)
    if got != expected_sha256:
        print(f"{path.name}: sha256 {got}, ожидалась {expected_sha256}", flush=True)
        return False
    side.write_text(expected_sha256 + "\n", encoding="utf-8")
    return True


def _download(url, dest, expected_size=None, expected_sha256=None):
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if _accept_download(dest, expected_size, expected_sha256):
        print(f"уже есть {dest.name}", flush=True)
        return dest
    if dest.is_file():
        dest.unlink()
    partial = dest.with_suffix(dest.suffix + ".part")
    resume = False
    if partial.is_file() and partial.stat().st_size > 0:
        if _range_supported(url):
            resume = True
            print(
                f"догружаю {dest.name} с {partial.stat().st_size / 1e6:.0f} МБ",
                flush=True,
            )
        else:
            print(
                f"{dest.name}: сервер не отдаёт Range. "
                f"Недокачанные {partial.stat().st_size / 1e6:.0f} МБ нельзя продолжить, качаю с начала.",
                flush=True,
            )
            partial.unlink()
    else:
        print(f"качаю {dest.name}", flush=True)
    attempts = 3
    for attempt in range(1, attempts + 1):
        cmd = [
            _curl_bin(), "-L", "--fail", "--retry", "8", "--retry-delay", "2",
            "-A", "InkNotes/stage4", "-o", str(partial),
        ]
        if resume:
            cmd.extend(["-C", "-"])
        cmd.append(url)
        err_path = partial.with_suffix(partial.suffix + ".err")
        err_handle = err_path.open("wb")
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=err_handle)
        last_size = -1
        last_change = time.monotonic()
        while True:
            code = proc.poll()
            size = partial.stat().st_size if partial.is_file() else 0
            now = time.monotonic()
            if size != last_size:
                last_size = size
                last_change = now
                expected = f" / {expected_size / 1e6:.0f}" if expected_size else ""
                print(f"  {dest.name}: {size / 1e6:.0f}{expected} МБ", flush=True)
                _note_progress("download", f"{dest.name} {size}/{expected_size or '?'}")
            elif code is None and now - last_change > 180:
                proc.kill()
                proc.wait()
                print(f"{dest.name}: три минуты без новых байт, обрываю попытку {attempt}", flush=True)
                code = -1
                break
            if code is not None:
                break
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                continue
        err_handle.close()
        err = err_path.read_text(encoding="utf-8", errors="replace")[-500:] if err_path.is_file() else ""
        if code == 0 and partial.is_file():
            break
        print(f"попытка {attempt}/{attempts} не удалась, код {code}. {err}", flush=True)
        if attempt == attempts:
            raise SystemExit(f"скачивание {dest.name} оборвалось, код {code}")
        resume = partial.is_file() and partial.stat().st_size > 0 and _range_supported(url)
        if not resume and partial.is_file():
            partial.unlink()
    partial.replace(dest)
    if not _accept_download(dest, expected_size, expected_sha256):
        dest.unlink()
        raise SystemExit(f"{dest.name} скачался, но размер или сумма не совпали")
    print(f"готово {dest.name}, {dest.stat().st_size / 1e6:.1f} МБ", flush=True)
    return dest


def fetch_musicorpus():
    """Архив на локальный диск. На Диск Google он не пишется."""
    archive = SRC / "musicorpus" / "musicorpus_v1.0.zip"
    print(
        f"MusiCorpus: жду {MUSICORPUS_BYTES} байт, sha256 {MUSICORPUS_SHA256}",
        flush=True,
    )
    _download(MUSICORPUS_URL, archive, MUSICORPUS_BYTES, MUSICORPUS_SHA256)
    return archive


def extract_berceuse_page():
    """Folio f3 из полного parquet Дебюсси. Байты совпадают с fullpage-0011.jpg."""
    dest = SRC / "debussy" / "images" / "fullpage-0011.jpg"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and hashlib.sha256(dest.read_bytes()).hexdigest() == BERCEUSE_PAGE_SHA256:
        print(f"страница Berceuse уже есть: {dest}", flush=True)
        return dest
    parquet = _download(
        FULLPAGE_URL,
        SRC / "debussy" / "fullpage.parquet",
        FULLPAGE_BYTES,
        FULLPAGE_SHA256,
    )
    import pyarrow.parquet as pq

    table = pq.read_table(parquet, columns=["filename", "image"])
    names = table.column("filename").to_pylist()
    if BERCEUSE_PARQUET_NAME not in names:
        raise SystemExit(f"в полном parquet нет {BERCEUSE_PARQUET_NAME}")
    raw = table.column("image")[names.index(BERCEUSE_PARQUET_NAME)].as_py()["bytes"]
    got = hashlib.sha256(raw).hexdigest()
    if got != BERCEUSE_PAGE_SHA256:
        raise SystemExit(f"folio f3: sha256 {got}, ожидалась {BERCEUSE_PAGE_SHA256}")
    dest.write_bytes(raw)
    print(f"folio f3 записан: {dest}, {len(raw)} байт", flush=True)
    return dest


def _maybe_fetch():
    if os.environ.get("INKNOTES_FETCH") != "1":
        return
    baro = SRC / "baromuscima" / "src" / "images"
    if not baro.is_dir():
        archive = _download(
            "http://pages.cvc.uab.es/abaro/datasets/MUSCIMA_ABARO.zip",
            SRC / "baromuscima" / "BaroMuscima.zip",
        )
        unpacked = SRC / "baromuscima" / "src"
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(unpacked)
    llinas = SRC / "llinas" / "src"
    if not llinas.is_dir():
        archive = _download(
            "http://pages.cvc.uab.es/abaro/datasets/ABaro_HistoricalScores.zip",
            SRC / "llinas" / "ABaro_HistoricalScores.zip",
        )
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(SRC / "llinas" / "src")
    fornes = SRC / "fornes" / "src"
    if not fornes.is_dir():
        archive = _download(
            "https://github.com/apacha/OMR-Datasets/releases/download/datasets/Music_Symbols.zip",
            SRC / "fornes" / "Music_Symbols.zip",
        )
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(SRC / "fornes" / "src")
    debussy = SRC / "debussy" / "system.parquet"
    if not debussy.is_file():
        _download(
            "https://huggingface.co/datasets/HugoSchtr/debussy-omr-system-lvl/resolve/main/data/test-00000-of-00001.parquet",
            debussy,
        )
    if os.environ.get("INKNOTES_MUSICORPUS") == "1":
        # Конвертер читает станы прямо из zip. Полная распаковка 129 тысяч файлов не нужна.
        fetch_musicorpus()


def _staff_bands(image, count):
    if count <= 1:
        return [(0, image.height)]
    try:
        import numpy as np
    except ImportError:
        return None
    gray = np.asarray(image.convert("L"), dtype="float32")
    ink = (gray < 180).mean(axis=1)
    smooth = np.convolve(ink, np.ones(21) / 21, mode="same")
    height = len(smooth)
    lo = int(height * 0.12)
    hi = int(height * 0.88)
    if hi - lo < 30:
        return None
    work = smooth.copy()
    work[:lo] = work.max() + 1
    work[hi:] = work.max() + 1
    cuts = []
    for _ in range(count - 1):
        index = int(work[lo:hi].argmin()) + lo
        left = smooth[max(0, index - 70) : index]
        right = smooth[index + 1 : index + 70]
        if left.size == 0 or right.size == 0:
            return None
        if float(smooth[index]) > 0.55 * min(float(left.max()), float(right.max())):
            return None
        cuts.append(index)
        pad = max(12, int(height * 0.08))
        work[max(lo, index - pad) : min(hi, index + pad)] = work.max() + 1
    bounds = [0, *sorted(cuts), height]
    spans = list(zip(bounds, bounds[1:]))
    for start, stop in spans:
        if float(smooth[start:stop].max()) < 0.008:
            return None
    return spans


def _debussy_documents():
    parquet = SRC / "debussy" / "system.parquet"
    if not parquet.is_file():
        return []
    import pyarrow.parquet as pq

    table = pq.read_table(parquet, columns=["document_id"])
    return table.column("document_id").to_pylist()


# fullpage-0011 — это folio f3 рукописи 12148_btv1b10076394j (Berceuse héroïque).
# Folio f5 той же рукописи. В учёбу не попадает ни одна система этого document_id.
NEVER_TRAIN_DOCUMENTS = {
    "12148_btv1b10076394j",
}


def _convert_debussy(rows):
    folder = SRC / "debussy"
    images = folder / "images"
    if not images.is_dir():
        print("Дебюсси: картинок систем нет, пропуск", flush=True)
        return
    documents = _debussy_documents()
    kept = 0
    skipped = 0
    systems = sorted(images.glob("system-*.jpg"))
    for seen, image_path in enumerate(systems, start=1):
        stem = image_path.stem
        xml_path = folder / "gt" / f"{stem}.musicxml"
        if not xml_path.is_file():
            continue
        index_text = stem.split("-")[-1]
        document = documents[int(index_text)] if index_text.isdigit() and int(index_text) < len(documents) else stem
        split = "test" if document in NEVER_TRAIN_DOCUMENTS else hash_split(document)
        try:
            streams = staff_streams(xml_path)
        except ET.ParseError:
            skipped += 1
            continue
        if len(streams) < 2:
            skipped += 1
            continue
        with Image.open(image_path) as image:
            bands = _staff_bands(image, len(streams))
            if not bands:
                skipped += 1
                continue
            for (part_no, staff_no, tokens), (top, bottom) in zip(streams, bands):
                if len(tokens) < 2:
                    continue
                crop = image.crop((0, top, image.width, bottom))
                dest = OUT / "debussy" / f"{stem}-p{part_no}-s{staff_no}.png"
                dest.parent.mkdir(parents=True, exist_ok=True)
                crop.save(dest)
                rows.append(
                    _row(
                        f"debussy-{stem}-p{part_no}-s{staff_no}",
                        dest,
                        tokens,
                        split,
                        "debussy",
                        document,
                    )
                )
                kept += 1
        if seen % 50 == 0:
            print(f"  Дебюсси: систем {seen}/{len(systems)}, станов {kept}", flush=True)
    print(f"Дебюсси: станов {kept}, систем без разреза {skipped}", flush=True)


def _convert_baro(rows):
    root = SRC / "baromuscima" / "src"
    images = root / "images"
    if not images.is_dir():
        print("Baró: нет картинок, пропуск", flush=True)
        return
    grouped = {}
    pending = []
    for image in sorted(images.rglob("*.png")):
        official = {"validation": "val", "valid": "val"}.get(image.parent.name, image.parent.name)
        if official not in ("train", "val", "test"):
            official = "train"
        gt = root / "gt string" / image.parent.name / f"{image.stem}.txt"
        if not gt.is_file():
            continue
        tokens = _baro_tokens(gt)
        if not tokens:
            continue
        writer = image.stem.split("_", 1)[0]
        pending.append((image, tokens, official, writer))
        grouped.setdefault(writer, set()).add(official)
    forced = {}
    for writer, splits in grouped.items():
        if "test" in splits and splits != {"test"}:
            forced[writer] = "test"
        elif "train" in splits and "val" in splits:
            forced[writer] = "val"
    for image, tokens, official, writer in pending:
        rows.append(_row(f"baro-{image.stem}", image, tokens, forced.get(writer, official), "baro", writer))
    print(f"Baró: станов {len(pending)}", flush=True)


def _llinas_part(bar_id):
    """Имя в архиве — «партия-такт» одного мотета: 01-13 и 01-13b — партия 01.

    Партий ровно шесть, 01…06, мотет «Laudate Dominum». У 01-0 написано
    Tiple Primero, у 04-0 — Tiple 2. Номер такта внутри партии начинается
    заново. Отдельной таблицы соответствия нет. Выборку это не режет:
    весь мотет — один document и одна выборка.
    """
    part, sep, measure = bar_id.partition("-")
    if sep != "-" or len(part) != 2 or not part.isdigit() or not measure:
        return None
    if measure.endswith("b"):
        measure = measure[:-1]
    if not measure.isdigit():
        return None
    return part


def _convert_llinas(rows):
    root = SRC / "llinas" / "src"
    words = None
    for candidate in root.rglob("words"):
        if candidate.is_dir():
            words = candidate
            break
    if words is None:
        print("Llinàs: нет картинок, пропуск", flush=True)
        return
    pending = []
    for filename in ("gt_final.train.thresh", "gt_final.valid.thresh", "gt_final.test.thresh"):
        source = next(root.rglob(filename), None)
        if source is None:
            continue
        for line in source.read_text(encoding="utf-8", errors="replace").splitlines():
            if "$" not in line or "|" not in line:
                continue
            bar_id = line.split("$", 1)[0]
            part = _llinas_part(bar_id)
            if part is None:
                print("Llinàs: нет подтверждённого соответствия такта рукописи, корпус исключён.", flush=True)
                return
            image = words / f"{bar_id}.png"
            if not image.is_file():
                continue
            tokens = _llinas_tokens(line.split("|", 1)[1])
            if not tokens:
                continue
            pending.append((bar_id, image, tokens, part))
    found = {part for _bar, _image, _tokens, part in pending}
    if found != {f"{index:02d}" for index in range(1, 7)}:
        print("Llinàs: нет подтверждённого соответствия такта рукописи, корпус исключён.", flush=True)
        return
    # Шесть партий — один мотет одного писца. Официальные thresh режут партии
    # на три выборки. Отложить одну-две партии в тест, оставив остальные в учёбе,
    # значило бы учить и проверять одну и ту же руку и ту же пьесу. Весь мотет
    # остаётся в учёбе. Теста Llinàs нет.
    for bar_id, image, tokens, part in pending:
        rows.append(_row(f"llinas-{bar_id}", image, tokens, "train", "llinas", "llinas"))
    print(f"Llinàs: тактов {len(pending)}, один мотет, весь в учёбе, теста нет", flush=True)


def _musicorpus_document(subset, page, meta):
    """Один шифр — один документ. Официальный splits.json режет страницы одного шифра."""
    shelf = str((meta or {}).get("shelfmark") or "").strip()
    if shelf and shelf.lower() not in {"null", "none"}:
        return f"{subset}:{shelf}"
    stem, _, suffix = page.rpartition(".")
    if stem and suffix.isdigit():
        return f"{subset}:{stem}"
    return f"{subset}:{page}"


def _musicorpus_tokens(xml_bytes):
    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError:
        return None
    tokens = tokens_from_parts(_parts_from_root(root))
    if len(tokens) < 2:
        return None
    return tokens


def _convert_musicorpus_zip(rows, zip_path):
    import zipfile

    added = 0
    skipped = 0
    meta_cache = {}
    with zipfile.ZipFile(zip_path) as archive:
        names = archive.namelist()
        for name in names:
            parts = name.split("/")
            if len(parts) < 6 or parts[3] != "Staves" or parts[-1] != "transcription.musicxml":
                continue
            subset, page, staff = parts[1], parts[2], parts[4]
            image_name = "/".join(parts[:-1] + ["image.jpg"])
            if image_name not in archive.NameToInfo:
                skipped += 1
                continue
            key = (subset, page)
            if key not in meta_cache:
                meta_name = f"musicorpus_v1.0/{subset}/{page}/metadata.json"
                try:
                    meta_cache[key] = json.loads(archive.read(meta_name))
                except (KeyError, json.JSONDecodeError):
                    meta_cache[key] = {}
            tokens = _musicorpus_tokens(archive.read(name))
            if not tokens:
                skipped += 1
                continue
            document = _musicorpus_document(subset, page, meta_cache[key])
            dest = OUT / "musicorpus" / f"{subset}-{page}-s{staff}.jpg"
            if not dest.is_file():
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(archive.read(image_name))
            rows.append(
                _row(
                    f"musicorpus-{subset}-{page}-s{staff}",
                    dest,
                    tokens,
                    hash_split(document),
                    "musicorpus",
                    document,
                )
            )
            added += 1
            if added % 1000 == 0:
                print(f"  MusiCorpus: станов {added}", flush=True)
    documents = {row["document"] for row in rows if row["corpus"] == "musicorpus"}
    print(
        f"MusiCorpus: станов {added}, пропуск {skipped}, документов {len(documents)}. "
        "Выборка по шифру, официальный splits.json не используется: он кладёт страницы одного шифра в разные части.",
        flush=True,
    )


def _convert_musicorpus(rows):
    zip_path = SRC / "musicorpus" / "musicorpus_v1.0.zip"
    if zip_path.is_file() and zip_path.stat().st_size == MUSICORPUS_BYTES:
        _convert_musicorpus_zip(rows, zip_path)
        return
    print("MusiCorpus: архив на диск не скачан, в этой подготовке его нет", flush=True)


def prepare():
    check_positions()
    _maybe_fetch()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    _convert_baro(rows)
    _convert_llinas(rows)
    _convert_debussy(rows)
    _convert_musicorpus(rows)
    from hand_synth import generate

    synth_n = int(os.environ.get("INKNOTES_SYNTH", "48"))
    synth_dir = OUT / "synth"
    for row in generate(synth_dir, synth_n, SRC / "fornes" / "src"):
        rows.append(
            _row(row["id"], row["image"], row["tokens"], "train", "synth", row["document"])
        )
    print(f"синтетика: {synth_n} станов, только учёба", flush=True)
    rows = _collapse_documents(rows)
    _assert_no_leak(rows)
    out_path = OUT / "samples.jsonl"
    with out_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    counts = {}
    for row in rows:
        bucket = counts.setdefault(row["corpus"], {"train": 0, "val": 0, "test": 0})
        bucket[row["split"]] = bucket.get(row["split"], 0) + 1
    summary = {
        "samples": len(rows),
        "by_corpus": counts,
        "path": str(out_path),
        "never_train_documents": sorted(NEVER_TRAIN_DOCUMENTS),
        "llinas": "one motet, document llinas, all train, no test",
        "musicorpus": "included by shelfmark, official page split ignored",
        "jazzmus": "skipped, Hugging Face gated manual, data file HTTP 401",
    }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return summary


def main():
    import sys

    command = sys.argv[1] if len(sys.argv) > 1 else "prepare"
    if command == "prepare":
        prepare()
    elif command == "fetch-musicorpus":
        fetch_musicorpus()
    elif command == "check":
        check_positions()
        print("позиции обратимы")
    else:
        raise SystemExit("команда: prepare, fetch-musicorpus или check")


if __name__ == "__main__":
    main()
