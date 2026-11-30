"""Станы и знаки на целой рукописной странице.

Высоту не считаем и в MusicXML не собираем. Страница собирается из масок
MUSCIMA++: в архиве Гайича нет самих сканов CVC-MUSCIMA, есть чернила каждого
объекта. Детектор эти подписи не видит. Подписи нужны только чтобы сверить ответ.

Писатели 41–50 в отчёт. Остальные печатаются рядом, алгоритм на них не учится:
правил обучения нет, пороги одни и те же.
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from muscima_hand import HOLDOUT_FROM, RAW, load_page, writer_number

SKIP = {"staff", "staff_line", "staff_space"}
LINE_TOLERANCE = 6


def render_ink(nodes):
    height = max(node["top"] + node["height"] for node in nodes.values()) + 2
    width = max(node["left"] + node["width"] for node in nodes.values()) + 2
    ink = np.zeros((height, width), dtype=bool)
    for node in nodes.values():
        # staff_space — это залитый промежуток между линейками, не чернила.
        # staff — рамка всего стана. Линейки лежат отдельно, в staff_line.
        if node["name"] in {"staff", "staff_space"}:
            continue
        mask = node["mask"]
        if mask is None:
            continue
        top, left = node["top"], node["left"]
        ink[top : top + node["height"], left : left + node["width"]] |= mask.astype(bool)
    return ink


def _bands(hot):
    bands = []
    start = None
    gap = 0
    for index, flag in enumerate(hot):
        if flag:
            if start is None:
                start = index
            gap = 0
        elif start is not None:
            gap += 1
            if gap > 1:
                bands.append((start, index - gap + 1))
                start = None
                gap = 0
    if start is not None:
        bands.append((start, len(hot) - gap))
    return [(top, bottom) for top, bottom in bands if bottom > top]


def detect_staff_lines(ink):
    """Горизонтальные линейки: строка, где чернила тянутся через большую часть ширины."""
    row_ink = ink.sum(axis=1)
    columns = np.flatnonzero(ink.any(axis=0))
    if columns.size < 20:
        return []
    span = int(columns[-1] - columns[0] + 1)
    hot = row_ink >= max(80, int(0.42 * span))
    bands = _bands(hot)
    # Слишком толстая полоса — это не линейка, а слипшиеся знаки.
    return [(top, bottom) for top, bottom in bands if 1 <= (bottom - top) <= 12]


def group_staves(lines):
    """Пять близких линеек — один стан. Большой разрыв — следующий стан."""
    if not lines:
        return []
    centers = [0.5 * (top + bottom) for top, bottom in lines]
    gaps = np.diff(centers)
    if gaps.size == 0:
        return [lines]
    split_at = float(np.median(gaps) * 2.0)
    groups = [[lines[0]]]
    for line, gap in zip(lines[1:], gaps):
        if gap > split_at:
            groups.append([line])
        else:
            groups[-1].append(line)
    return [group for group in groups if len(group) >= 4]


def remove_staff_pixels(ink, bands):
    """Снять линейку, оставить штиль, головку и тактовую черту, которые её пересекают."""
    kept = ink.copy()
    height, width = ink.shape
    for top, bottom in bands:
        top = max(0, top)
        bottom = min(height, bottom)
        if bottom <= top:
            continue
        above = np.zeros(width, dtype=bool)
        below = np.zeros(width, dtype=bool)
        if top > 0:
            above = ink[max(0, top - 3) : top].any(axis=0)
        if bottom < height:
            below = ink[bottom : min(height, bottom + 3)].any(axis=0)
        crossing = above | below
        kept[top:bottom, ~crossing] = False
    return kept


def symbol_boxes(ink, min_area=24):
    """Связные куски чернил. Линейка уже снята, поэтому кусок — это знак или его часть."""
    height, width = ink.shape
    parent = []

    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left, right):
        left, right = find(left), find(right)
        if left != right:
            parent[right] = left

    previous = []
    for y in range(height):
        xs = np.flatnonzero(ink[y])
        if xs.size == 0:
            previous = []
            continue
        cuts = np.flatnonzero(np.diff(xs) > 1)
        starts = np.concatenate(([xs[0]], xs[cuts + 1]))
        ends = np.concatenate((xs[cuts], [xs[-1]]))
        current = []
        for x0, x1 in zip(starts.tolist(), ends.tolist()):
            index = len(parent)
            parent.append(index)
            for px0, px1, pindex in previous:
                if x1 + 1 >= px0 and x0 - 1 <= px1:
                    union(index, pindex)
            current.append((x0, x1, index))
        previous = current

    if not parent:
        return []
    boxes = {}
    # Второй проход дорогой. Рамки копим по корню во время первого нельзя,
    # потому что корень ещё прыгает. Ниже короче: снова по строкам, но уже с find.
    parent_of_run = []
    runs = []
    previous = []
    for y in range(height):
        xs = np.flatnonzero(ink[y])
        if xs.size == 0:
            previous = []
            continue
        cuts = np.flatnonzero(np.diff(xs) > 1)
        starts = np.concatenate(([xs[0]], xs[cuts + 1]))
        ends = np.concatenate((xs[cuts], [xs[-1]]))
        current = []
        for x0, x1 in zip(starts.tolist(), ends.tolist()):
            # Индекс прогона совпадает с порядком в первом проходе.
            index = len(parent_of_run)
            parent_of_run.append(index)
            current.append((x0, x1, index))
            runs.append((y, x0, x1, index))
        previous = current
    bounds = {}
    for y, x0, x1, index in runs:
        root = find(index)
        box = bounds.get(root)
        if box is None:
            bounds[root] = [x0, y, x1, y, x1 - x0 + 1]
        else:
            box[0] = min(box[0], x0)
            box[1] = min(box[1], y)
            box[2] = max(box[2], x1)
            box[3] = max(box[3], y)
            box[4] += x1 - x0 + 1
    found = []
    for left, top, right, bottom, area in bounds.values():
        if area < min_area:
            continue
        if area > 0.2 * height * width:
            continue
        found.append((left, top, right - left + 1, bottom - top + 1))
    return found


def truth_boxes(nodes):
    items = []
    for node in nodes.values():
        if node["name"] in SKIP or node["mask"] is None:
            continue
        items.append([node["left"], node["top"], node["width"], node["height"]])
    if not items:
        return []
    parent = list(range(len(items)))

    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def near(a, b):
        ax2, ay2 = a[0] + a[2], a[1] + a[3]
        bx2, by2 = b[0] + b[2], b[1] + b[3]
        dx = max(0, b[0] - ax2, a[0] - bx2)
        dy = max(0, b[1] - ay2, a[1] - by2)
        return max(dx, dy) <= 2

    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            if near(items[i], items[j]):
                parent[find(j)] = find(i)
    merged = {}
    for index, box in enumerate(items):
        root = find(index)
        got = merged.get(root)
        if got is None:
            merged[root] = box[:]
        else:
            x1 = min(got[0], box[0])
            y1 = min(got[1], box[1])
            x2 = max(got[0] + got[2], box[0] + box[2])
            y2 = max(got[1] + got[3], box[1] + box[3])
            merged[root] = [x1, y1, x2 - x1, y2 - y1]
    return list(merged.values())


def iou(a, b):
    ax2, ay2 = a[0] + a[2], a[1] + a[3]
    bx2, by2 = b[0] + b[2], b[1] + b[3]
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union else 0.0


def match_lines(found, truth, tolerance):
    used = set()
    hits = 0
    for center in found:
        best = None
        best_distance = tolerance + 1
        for index, truth_center in enumerate(truth):
            if index in used:
                continue
            distance = abs(center - truth_center)
            if distance < best_distance:
                best = index
                best_distance = distance
        if best is not None:
            used.add(best)
            hits += 1
    return hits


def match_boxes(found, truth, threshold=0.5):
    pairs = []
    for findex, fbox in enumerate(found):
        for tindex, tbox in enumerate(truth):
            score = iou(fbox, tbox)
            if score >= threshold:
                pairs.append((score, findex, tindex))
    pairs.sort(reverse=True)
    used_f, used_t = set(), set()
    hits = 0
    for score, findex, tindex in pairs:
        if findex in used_f or tindex in used_t:
            continue
        used_f.add(findex)
        used_t.add(tindex)
        hits += 1
    return hits


def staff_centers(nodes):
    return sorted(
        node["top"] + node["height"] / 2
        for node in nodes.values()
        if node["name"] == "staff_line"
    )


def detect(ink):
    lines = detect_staff_lines(ink)
    staves = group_staves(lines)
    symbols = symbol_boxes(remove_staff_pixels(ink, lines))
    return lines, staves, symbols


def draw_overlay(ink, lines, symbols, path):
    image = Image.fromarray(np.where(ink, 0, 255).astype(np.uint8), mode="L").convert("RGB")
    draw = ImageDraw.Draw(image)
    width = ink.shape[1]
    for top, bottom in lines:
        draw.rectangle((0, top, width - 1, max(top, bottom - 1)), outline=(40, 90, 220))
    for left, top, box_w, box_h in symbols:
        draw.rectangle((left, top, left + box_w, top + box_h), outline=(200, 40, 40))
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)


def f1(hits, found, truth):
    precision = hits / found if found else 0.0
    recall = hits / truth if truth else 0.0
    if precision + recall == 0:
        return precision, recall, 0.0
    return precision, recall, 2 * precision * recall / (precision + recall)


def evaluate(limit=None, overlay=None):
    files = sorted(RAW.glob("*.xml"))
    if not files:
        raise SystemExit(f"Нет разметки MUSCIMA++ в {RAW}. Сначала нужен архив v1.0.")
    totals = {
        "holdout": dict(line_hit=0, line_found=0, line_true=0, box_hit=0, box_found=0, box_true=0, staff_hit=0, staff_true=0, pages=0),
        "rest": dict(line_hit=0, line_found=0, line_true=0, box_hit=0, box_found=0, box_true=0, staff_hit=0, staff_true=0, pages=0),
    }
    shown = False
    for path in files:
        writer = writer_number(path)
        bucket = "holdout" if writer >= HOLDOUT_FROM else "rest"
        if limit is not None and totals[bucket]["pages"] >= limit:
            continue
        nodes = load_page(path)
        ink = render_ink(nodes)
        lines, staves, symbols = detect(ink)
        truth_lines = staff_centers(nodes)
        found_centers = [0.5 * (top + bottom) for top, bottom in lines]
        line_hits = match_lines(found_centers, truth_lines, LINE_TOLERANCE)
        truth = truth_boxes(nodes)
        box_hits = match_boxes(symbols, truth)
        truth_staves = sorted(
            node["top"] + node["height"] / 2
            for node in nodes.values()
            if node["name"] == "staff"
        )
        found_staves = []
        for group in staves:
            centers = [0.5 * (top + bottom) for top, bottom in group]
            found_staves.append(sum(centers) / len(centers))
        staff_hits = match_lines(found_staves, truth_staves, 40)
        row = totals[bucket]
        row["line_hit"] += line_hits
        row["line_found"] += len(lines)
        row["line_true"] += len(truth_lines)
        row["box_hit"] += box_hits
        row["box_found"] += len(symbols)
        row["box_true"] += len(truth)
        row["staff_hit"] += staff_hits
        row["staff_found"] = row.get("staff_found", 0) + len(found_staves)
        row["staff_true"] += len(truth_staves)
        row["pages"] += 1
        print(
            f"{path.name}  линеек {line_hits}/{len(truth_lines)}  "
            f"станов {staff_hits}/{len(truth_staves)}  знаков {box_hits}/{len(truth)}",
            flush=True,
        )
        if overlay and bucket == "holdout" and not shown:
            draw_overlay(ink, lines, symbols, Path(overlay))
            shown = True
            print(f"Пример страницы: {overlay}")
    return totals


def report(totals):
    print()
    for name, title in (("holdout", "Писатели 41–50, в обучение не входят"), ("rest", "Писатели 1–40, тем же правилом")):
        row = totals[name]
        if row["pages"] == 0:
            continue
        lp, lr, lf = f1(row["line_hit"], row["line_found"], row["line_true"])
        bp, br, bf = f1(row["box_hit"], row["box_found"], row["box_true"])
        print(title)
        print(f"  страниц: {row['pages']}")
        print(
            f"  линейки стана, допуск {LINE_TOLERANCE} пкс: "
            f"точность {lp:.1%}, полнота {lr:.1%}, F1 {lf:.1%} "
            f"({row['line_hit']} из {row['line_true']} верных, найдено {row['line_found']})"
        )
        sp, sr, sf = f1(row["staff_hit"], row.get("staff_found", 0), row["staff_true"])
        print(
            f"  станы, допуск 40 пкс: точность {sp:.1%}, полнота {sr:.1%}, F1 {sf:.1%} "
            f"({row['staff_hit']} из {row['staff_true']}, найдено {row.get('staff_found', 0)})"
        )
        print(
            f"  знаки, пересечение рамок от 0.5: "
            f"точность {bp:.1%}, полнота {br:.1%}, F1 {bf:.1%} "
            f"({row['box_hit']} из {row['box_true']} кусков чернил, найдено {row['box_found']})"
        )


def main():
    parser = argparse.ArgumentParser(description="Найти станы и знаки на рукописной странице MUSCIMA++")
    parser.add_argument("--limit", type=int, default=None, help="сколько страниц каждой части смотреть")
    parser.add_argument("--overlay", default="checkpoints/page_overlay.png", help="картинка одной проверочной страницы")
    args = parser.parse_args()
    totals = evaluate(limit=args.limit, overlay=args.overlay)
    report(totals)


if __name__ == "__main__":
    main()
