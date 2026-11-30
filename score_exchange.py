"""Обмен распознанного стана со всеми основными нотными форматами.

Главный файл — MusicXML. Его открывает Sibelius: друг-музыкант правит ошибки
распознавания и сохраняет обратно. Этот файл читается в те же токены, что и
обучение этапа 4а, и становится эталоном.

Из тех же токенов пишутся MIDI, MEI, **kern, ABC, LilyPond и PDF.
PDF рисует Verovio (страница SVG), PyMuPDF собирает из них PDF.
Обратно в токены читаются MusicXML, MEI и **kern — и правки Sibelius,
и чужие датасеты.
"""

import json
import re
import shutil
import tempfile
from pathlib import Path

from stage4_convert import (
    QUARTERS,
    TOKEN_ALTER,
    _default_clef,
    compile_tokens,
    musicxml_to_tokens,
    name_to_index,
    note_facts,
    pitch_of,
    signature_alter,
    staff_streams,
    tokens_to_musicxml,
)


def import_to_tokens(path):
    """MusicXML, MEI или **kern → токены эталона."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in (".xml", ".musicxml", ".mxl"):
        return musicxml_to_tokens(path)
    if suffix == ".mei":
        return musicxml_to_tokens(_mei_to_musicxml(path))
    if suffix in (".krn", ".kern", ".hum"):
        return musicxml_to_tokens(_kern_to_musicxml(path))
    raise SystemExit(f"не читаю формат {suffix}: нужны MusicXML, MEI или kern")


def import_staff_targets(path):
    """Каждый стан отдельно, чтобы положить эталон рядом с картинкой стана."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in (".xml", ".musicxml", ".mxl"):
        source = path
    else:
        source = _mei_to_musicxml(path) if suffix == ".mei" else _kern_to_musicxml(path)
    return [{"part": part, "staff": staff, "tokens": tokens} for part, staff, tokens in staff_streams(source)]


def _quarter_length(note):
    base = QUARTERS.get(note["dur"], 1.0)
    length = base
    extra = base
    for _ in range(note["dots"]):
        extra /= 2
        length += extra
    if note.get("tuplet"):
        normal = 4 if note["tuplet"] in (5, 6) else 2
        length *= normal / note["tuplet"]
    return length


def _alter_of(note, step, octave, staff, fifths, carry):
    key = (staff, step, octave)
    if note.get("accidental") in TOKEN_ALTER:
        alter = TOKEN_ALTER[note["accidental"]]
        carry[key] = alter
        return alter
    if key in carry:
        return carry[key]
    return signature_alter(fifths, step)


def _iter_groups(tokens):
    """По станам, в том же порядке, что и note_facts: такт, стан, голос."""
    fifths = 0
    clefs = {}
    for part in compile_tokens(tokens):
        for measure in part["measures"]:
            clefs.update(measure["clefs"])
            if measure["fifths"] is not None:
                fifths = measure["fifths"]
            carry = {}
            grouped = {}
            for (staff, voice), notes in measure["voices"].items():
                sign, line_no = clefs.get(staff, _default_clef(staff))
                cells = []
                for note in notes:
                    step, octave = pitch_of(name_to_index(note["pos"]), sign, line_no)
                    alter = 0 if note["rest"] else _alter_of(note, step, octave, staff, fifths, carry)
                    if note["chord"] and cells:
                        cells[-1].append((note, step, alter, octave))
                    else:
                        cells.append([(note, step, alter, octave)])
                grouped.setdefault(staff, []).append((voice, cells))
            if not grouped and not measure["clefs"] and measure["time"] is None and measure["fifths"] is None:
                continue
            yield measure, fifths, clefs, grouped


def kern_text(tokens):
    """**kern: по позвоночнику на стан. Высота абсолютная, так что ключ её не сдвигает."""
    staves = []
    for _measure, _fifths, clefs, grouped in _iter_groups(tokens):
        for staff in grouped:
            if staff not in staves:
                staves.append(staff)
        for staff in clefs:
            if staff not in staves:
                staves.append(staff)
    if not staves:
        staves = [1]
    # В **kern левый позвоночник — нижний стан. music21 читает его последней партией,
    # а fold снова кладёт первую партию на первый стан.
    staves = list(reversed(staves))
    columns = {staff: [] for staff in staves}

    def add(staff, text):
        for other in staves:
            columns[other].append(text if other == staff else "*" if text.startswith("*") else ".")

    def add_all(text):
        for staff in staves:
            columns[staff].append(text)

    header_done = False
    for measure, fifths, clefs, grouped in _iter_groups(tokens):
        if not header_done:
            for staff in staves:
                sign, line_no = clefs.get(staff, _default_clef(staff))
                add(staff, f"*clef{sign}{line_no}")
            add_all("*k[]")
            if measure["time"]:
                beats, beat_type = measure["time"]
                add_all(f"*M{beats}/{beat_type}")
            header_done = True
        for staff in staves:
            for _voice, cells in sorted(grouped.get(staff, [])):
                for cell in cells:
                    add(staff, " ".join(_kern_note(item, fifths) for item in cell))
        add_all("=")
    lines = ["\t".join("**kern" for _ in staves)]
    width = max((len(column) for column in columns.values()), default=0)
    for index in range(width):
        lines.append("\t".join(column[index] if index < len(column) else "." for column in columns.values()))
    lines.append("\t".join("*-" for _ in staves))
    return "\n".join(lines) + "\n"


def _kern_note(item, fifths):
    note, step, alter, octave = item
    if note["tuplet"]:
        number = str(max(1, int(round(4.0 / max(_quarter_length(note), 1 / 64)))))
    else:
        number = {
            "quadruple_whole": "1%4",
            "double_whole": "0",
            "whole": "1",
            "half": "2",
            "quarter": "4",
            "eighth": "8",
            "sixteenth": "16",
            "thirty_second": "32",
            "sixty_fourth": "64",
        }.get(note["dur"], "4") + "." * note["dots"]
    if note["rest"]:
        return f"{number}r"
    letters = _kern_letters(step, octave)
    # Знак пишем в саму ноту. music21 не всегда применяет *k[], и диез из ключа теряется.
    if alter > 0:
        suffix = "#" * alter
    elif alter < 0:
        suffix = "-" * (-alter)
    elif signature_alter(fifths, step):
        suffix = "n"
    else:
        suffix = ""
    pitch = letters + suffix
    if note["grace"]:
        return f"{number}q{pitch}"
    return f"{number}{pitch}"


def _kern_letters(step, octave):
    if octave >= 4:
        return step.lower() * (octave - 3)
    return step.upper() * (4 - octave)


def abc_text(tokens):
    """ABC с голосом на каждый стан. L:1/4, высота от средней октавы."""
    lines = ["X:1", "T:InkNotes", "L:1/4"]
    meter = "4/4"
    fifths = 0
    staves = []
    clef_names = {}
    body = []
    for measure, measure_fifths, clefs, grouped in _iter_groups(tokens):
        fifths = measure_fifths
        if measure["time"]:
            meter = f"{measure['time'][0]}/{measure['time'][1]}"
        for staff, (sign, _line) in clefs.items():
            clef_names[staff] = {"G": "treble", "F": "bass", "C": "alto"}.get(sign, "treble")
        for staff in list(clefs) + list(grouped):
            if staff not in staves:
                staves.append(staff)
        for staff in staves:
            chunks = []
            for _voice, cells in sorted(grouped.get(staff, [])):
                for cell in cells:
                    chunks.append(_abc_cell(cell))
            if chunks:
                body.append(f"[V:{staff}] " + " ".join(chunks))
        body.append(f"[V:{staves[0] if staves else 1}] |")
    lines.append(f"M:{meter}")
    lines.append(f"K:{_abc_key(fifths)}")
    for staff in staves or [1]:
        lines.append(f"V:{staff} clef={clef_names.get(staff, 'treble')}")
    # ключ по стану дописываем точнее, если он известен из первой группы
    lines.extend(body)
    return "\n".join(lines) + "\n"


def _abc_key(fifths):
    sharp = ["C", "G", "D", "A", "E", "B", "F#", "C#"]
    flat = ["C", "F", "Bb", "Eb", "Ab", "Db", "Gb", "Cb"]
    if fifths >= 0:
        return sharp[min(fifths, len(sharp) - 1)]
    return flat[min(-fifths, len(flat) - 1)]


def _abc_cell(cell):
    pieces = [_abc_one(item) for item in cell]
    if len(pieces) == 1:
        return pieces[0]
    # Длительность в ABC у аккорда одна, её берём с первой ноты.
    duration = _abc_duration(_quarter_length(cell[0][0]))
    names = []
    for item in cell:
        names.append(_abc_pitch(item) )
    return "[" + "".join(names) + "]" + duration


def _abc_one(item):
    note, _step, _alter, _octave = item
    if note["rest"]:
        return "z" + _abc_duration(_quarter_length(note))
    token = _abc_pitch(item) + _abc_duration(_quarter_length(note))
    if note["grace"]:
        token = "{" + token + "}"
    return token


def _abc_pitch(item):
    _note, step, alter, octave = item
    accidental = {1: "^", -1: "_", 2: "^^", -2: "__"}.get(alter, "")
    if octave >= 5:
        name = step.lower() + "'" * (octave - 5)
    elif octave == 4:
        name = step.upper()
    else:
        name = step.upper() + "," * (4 - octave)
    return accidental + name


def _abc_duration(length):
    from fractions import Fraction

    frac = Fraction(length).limit_denominator(32)
    if frac == 1:
        return ""
    if frac.denominator == 1:
        return str(frac.numerator)
    if frac.numerator == 1:
        return f"/{frac.denominator}"
    return f"{frac.numerator}/{frac.denominator}"


def lily_text(tokens):
    """Исходник LilyPond. Бинарник lilypond не нужен: PDF рисует Verovio."""
    staves = []
    chunks = {}
    meter = "4/4"
    for measure, _fifths, clefs, grouped in _iter_groups(tokens):
        if measure["time"]:
            meter = f"{measure['time'][0]}/{measure['time'][1]}"
        for staff in list(clefs) + list(grouped):
            if staff not in staves:
                staves.append(staff)
                chunks[staff] = []
        for staff in staves:
            sign, _line = clefs.get(staff, _default_clef(staff))
            if not chunks[staff]:
                chunks[staff].append({"G": "\\clef treble", "F": "\\clef bass", "C": "\\clef alto"}.get(sign, "\\clef treble"))
                chunks[staff].append(f"\\time {meter}")
            for _voice, cells in sorted(grouped.get(staff, [])):
                for cell in cells:
                    chunks[staff].append(_lily_cell(cell))
            chunks[staff].append("|")
    if not staves:
        staves = [1]
        chunks[1] = ["\\clef treble", "\\time 4/4", "s1"]
    bodies = []
    for staff in staves:
        bodies.append("    \\new Staff {\n      " + " ".join(chunks[staff]) + "\n    }")
    inside = "\n".join(bodies)
    if len(staves) > 1:
        inside = "  <<\n" + inside + "\n  >>"
    return '\\version "2.24.0"\n\\score {\n' + inside + "\n  \\layout { }\n}\n"


def _lily_cell(cell):
    if len(cell) == 1:
        return _lily_one(cell[0])
    duration = _lily_duration(cell[0][0])
    names = " ".join(_lily_pitch(item) for item in cell if not item[0]["rest"])
    return f"<{names}>{duration}"


def _lily_one(item):
    note, _step, _alter, _octave = item
    duration = _lily_duration(note)
    if note["rest"]:
        return "r" + duration
    token = _lily_pitch(item) + duration
    if note["grace"]:
        return "\\grace " + token
    return token


def _lily_pitch(item):
    _note, step, alter, octave = item
    name = step.lower()
    name += {1: "is", -1: "es", 2: "isis", -2: "eses"}.get(alter, "")
    if octave > 3:
        name += "'" * (octave - 3)
    elif octave < 3:
        name += "," * (3 - octave)
    return name


def _lily_duration(note):
    written = {"whole": "1", "half": "2", "quarter": "4", "eighth": "8", "sixteenth": "16",
               "thirty_second": "32", "sixty_fourth": "64", "double_whole": "\\breve",
               "quadruple_whole": "\\longa"}.get(note["dur"], "4")
    if written.startswith("\\"):
        return written + ("." * note["dots"])
    return written + ("." * note["dots"])


def export_bundle(tokens, dest):
    """Токены распознавания → папка со всеми форматами."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    musicxml = dest / "score.musicxml"
    tokens_to_musicxml(tokens, musicxml)
    written = {"musicxml": str(musicxml)}
    written.update(_export_music21(musicxml, dest))
    written.update(_export_verovio(musicxml, dest))
    return written


def _export_music21(musicxml, dest):
    """MIDI пишет music21. ABC, kern и LilyPond собираются здесь: у music21
    запись ABC и kern — заглушка, а LilyPond требует установленный бинарник.
    """
    from music21 import converter

    written = {}
    try:
        score = converter.parse(str(musicxml))
        target = dest / "score.mid"
        score.write("midi", fp=str(target))
        written["midi"] = str(target)
    except Exception as exc:
        written["midi"] = f"ошибка: {exc.__class__.__name__}: {exc}"
    tokens = musicxml_to_tokens(musicxml)
    (dest / "score.krn").write_text(kern_text(tokens), encoding="utf-8")
    (dest / "score.abc").write_text(abc_text(tokens), encoding="utf-8")
    (dest / "score.ly").write_text(lily_text(tokens), encoding="utf-8")
    written["humdrum"] = str(dest / "score.krn")
    written["abc"] = str(dest / "score.abc")
    written["lilypond"] = str(dest / "score.ly")
    return written


def _export_verovio(musicxml, dest):
    import verovio

    written = {}
    verovio.enableLog(verovio.LOG_OFF)
    toolkit = verovio.toolkit()
    try:
        toolkit.setOptions(json.dumps({
            "scale": 40,
            "pageWidth": 2100,
            "pageHeight": 2970,
            "adjustPageHeight": True,
            "footer": "none",
        }))
    except Exception:
        pass
    if not toolkit.loadData(musicxml.read_text(encoding="utf-8")):
        written["mei"] = "ошибка: Verovio не прочитал MusicXML"
        written["pdf"] = written["mei"]
        return written
    mei = toolkit.getMEI()
    mei_path = dest / "score.mei"
    mei_path.write_text(mei, encoding="utf-8")
    written["mei"] = str(mei_path)
    try:
        import fitz
    except ImportError as exc:
        written["pdf"] = f"ошибка: нет PyMuPDF ({exc})"
        return written
    pdf = fitz.open()
    try:
        for page in range(1, toolkit.getPageCount() + 1):
            svg = toolkit.renderToSVG(page)
            svg_doc = fitz.open(stream=svg.encode("utf-8"), filetype="svg")
            piece = fitz.open("pdf", svg_doc.convert_to_pdf())
            pdf.insert_pdf(piece)
            svg_doc.close()
            piece.close()
        pdf_path = dest / "score.pdf"
        pdf.save(str(pdf_path))
        written["pdf"] = str(pdf_path)
    finally:
        pdf.close()
    return written


def _mei_to_musicxml(path):
    """MEI → временный MusicXML. Сначала music21, затем partitura.

    У Verovio бывают пустые ключи sameas и beamSpan без концов. music21 на них
    падает, хотя высота нот в файле цела. Такие теги снимаем до чтения.
    """
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    text = re.sub(r"<beamSpan\b[^>]*/>", "", text)
    text = re.sub(r"<clef\b(?![^>]*\bshape=)[^>]*/>", "", text)
    cleaned = path.with_suffix(".clean.mei")
    cleaned.write_text(text, encoding="utf-8")
    try:
        from music21 import converter

        score = converter.parse(str(cleaned))
        dest = path.with_suffix(".from-mei.musicxml")
        written = score.write("musicxml", fp=str(dest))
        return Path(str(written))
    except Exception:
        import partitura as pt

        score = pt.load_mei(str(cleaned))
        dest = path.with_suffix(".from-mei.musicxml")
        pt.save_musicxml(score, str(dest))
        return dest


def _kern_to_musicxml(path):
    path = Path(path)
    from music21 import converter

    score = converter.parse(str(path))
    dest = path.with_suffix(".from-kern.musicxml")
    score.write("musicxml", fp=str(dest))
    return dest


def _pitch_row(fact):
    return fact


def _same_pitches(left, right):
    return [item[:7] for item in left] == [item[:7] for item in right]


def roundtrip(paths, dest):
    """Несколько MusicXML: токены → все форматы → токены. Печатает, что сошлось."""
    dest = Path(dest)
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    report = []
    for path in paths:
        path = Path(path)
        folder = dest / path.stem
        tokens = musicxml_to_tokens(path)
        rewritten = folder / "score.musicxml"
        folder.mkdir(parents=True, exist_ok=True)
        tokens_to_musicxml(tokens, rewritten)
        back = musicxml_to_tokens(rewritten)
        original_facts = note_facts(tokens)
        row = {
            "page": path.name,
            "tokens": len(tokens),
            "musicxml_tokens_equal": tokens == back,
            "pitches": len(original_facts),
        }
        bundle = export_bundle(tokens, folder)
        row["files"] = {key: Path(value).name if isinstance(value, str) and Path(value).is_file() else value for key, value in bundle.items()}
        for label, suffix in (("mei", ".mei"), ("kern", ".krn")):
            produced = bundle.get("mei" if label == "mei" else "humdrum")
            if not produced or not Path(str(produced)).is_file():
                row[label] = "файл не собрался"
                continue
            try:
                imported = import_to_tokens(produced)
                facts = note_facts(imported)
                row[label] = {
                    "pitches_equal": _same_pitches(original_facts, facts),
                    "imported_pitches": len(facts),
                }
                if not row[label]["pitches_equal"]:
                    row[label]["first_difference"] = _first_diff(original_facts, facts)
            except Exception as exc:
                row[label] = f"ошибка: {exc.__class__.__name__}: {exc}"
        report.append(row)
        print(
            f"{path.name}: токены {len(tokens)}, MusicXML {'сошёлся' if row['musicxml_tokens_equal'] else 'РАЗОШЁЛСЯ'}, "
            f"ноты {len(original_facts)}",
            flush=True,
        )
    (dest / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def _first_diff(left, right):
    for index, (one, other) in enumerate(zip(left, right)):
        if one[:7] != other[:7]:
            return {"index": index, "original": one[:7], "imported": other[:7]}
    return {"index": min(len(left), len(right)), "original_len": len(left), "imported_len": len(right)}


def main():
    import sys

    if len(sys.argv) < 2 or sys.argv[1] != "roundtrip":
        raise SystemExit("команда: python score_exchange.py roundtrip file.musicxml ...")
    paths = [Path(item) for item in sys.argv[2:]]
    if not paths:
        root = Path(__file__).resolve().parent / "data" / "raw" / "stage4" / "debussy" / "gt"
        paths = [
            root / "fullpage-0000.musicxml",
            root / "fullpage-0003.musicxml",
            root / "fullpage-0010.musicxml",
            root / "system-0453.musicxml",
            root / "system-0261.musicxml",
        ]
    missing = [path for path in paths if not path.is_file()]
    if missing:
        raise SystemExit(f"нет файла {missing[0]}")
    report = roundtrip(paths, Path(tempfile.mkdtemp(prefix="inknotes-exchange-")))
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
