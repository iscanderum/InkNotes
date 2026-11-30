"""Цифры очистки: пиксель против чистой страницы и этап 2 до и после.

Писатели 41–50. Порча синтетическая и одна и та же для «до» и «после»,
зерно фиксировано. H-DIBCO 2016, если файлы лежат в data/, считается
отдельно: эти сканы сеть не видела.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for _entry in (str(ROOT), str(HERE)):
    while _entry in sys.path:
        sys.path.remove(_entry)
    sys.path.insert(0, _entry)

from page_detect import detect, f1, match_boxes, match_lines, staff_centers, truth_boxes

from classical import _rotate, estimate_skew, otsu_page, restore_classical
from degrade import degrade
from metrics import accumulate, finish, pixel_scores, psnr
from model import WEIGHTS, load_model
from pages import dibco_pairs, music_xmls, read_gray, read_gt_ink, render_holdout
from restore import restore_network

METHODS = ("otsu", "classical", "unet")


def recognition_counts(image, nodes):
    ink = np.asarray(image) < 128
    lines, staves, symbols = detect(ink)
    truth_lines = staff_centers(nodes)
    found_lines = [0.5 * (top + bottom) for top, bottom in lines]
    line_hits = match_lines(found_lines, truth_lines, 6)
    truth = truth_boxes(nodes)
    box_hits = match_boxes(symbols, truth)
    truth_staves = sorted(
        node["top"] + node["height"] / 2 for node in nodes.values() if node["name"] == "staff"
    )
    found_staves = []
    for group in staves:
        centers = [0.5 * (top + bottom) for top, bottom in group]
        found_staves.append(sum(centers) / len(centers))
    staff_hits = match_lines(found_staves, truth_staves, 40)
    return {
        "line_hit": line_hits,
        "line_found": len(lines),
        "line_true": len(truth_lines),
        "staff_hit": staff_hits,
        "staff_found": len(found_staves),
        "staff_true": len(truth_staves),
        "box_hit": box_hits,
        "box_found": len(symbols),
        "box_true": len(truth),
        "pages": 1,
    }


def add_counts(total, row):
    for key, value in row.items():
        total[key] = total.get(key, 0) + value


def format_f1(hits, found, truth):
    precision, recall, score = f1(hits, found, truth)
    return f"точность {precision:.1%}, полнота {recall:.1%}, F1 {score:.1%} ({hits} из {truth}, найдено {found})"


def report_recognition(title, total):
    if not total or total.get("pages", 0) == 0:
        return
    print(f"  {title}, страниц {total['pages']}")
    print(f"    линейки, допуск 6 пкс: {format_f1(total['line_hit'], total['line_found'], total['line_true'])}")
    print(f"    станы, допуск 40 пкс: {format_f1(total['staff_hit'], total['staff_found'], total['staff_true'])}")
    print(f"    знаки, пересечение от 0.5: {format_f1(total['box_hit'], total['box_found'], total['box_true'])}")


def report_pixels(title, total):
    if not total or total.get("pages", 0) == 0:
        return
    done = finish(total)
    print(
        f"  {title}: F-measure {done['fmeasure']:.1%}, "
        f"точность {done['precision']:.1%}, полнота {done['recall']:.1%}, "
        f"PSNR {done['psnr']:.2f} дБ, страниц {done['pages']}"
    )


def eval_dibco(model, tile):
    _train, test = dibco_pairs()
    if not test:
        print("H-DIBCO 2016 не найдена, пиксельный отчёт только по нотам.")
        return
    totals = {name: {} for name in METHODS}
    for image_path, gt_path in test:
        gray = read_gray(image_path)
        truth = read_gt_ink(gt_path)
        if gray.shape != truth.shape:
            print(f"  пропуск {image_path.name}: размер не совпал с эталоном")
            continue
        pages = {
            "otsu": otsu_page(gray),
            "classical": restore_classical(gray, deskew=False)[0],
        }
        if model is not None:
            pages["unet"] = restore_network(gray, model, deskew=False, tile=tile)[0]
        truth_page = np.where(truth, np.uint8(0), np.uint8(255))
        for name, image in pages.items():
            scores = pixel_scores(image, truth_page)
            scores["psnr"] = psnr(image, truth_page)
            accumulate(totals[name], scores)
        print(f"  {image_path.name}", flush=True)
    print("H-DIBCO 2016, сеть эти сканы не видела")
    report_pixels("до очистки, Оцу", totals["otsu"])
    report_pixels("классика", totals["classical"])
    report_pixels("U-Net", totals["unet"])


def main():
    parser = argparse.ArgumentParser(description="Оценить очистку на отложенных страницах")
    parser.add_argument("--limit", type=int, default=None, help="сколько проверочных страниц смотреть")
    parser.add_argument("--no-unet", action="store_true")
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument("--seed", type=int, default=20261130)
    args = parser.parse_args()

    paths = music_xmls("holdout")
    if args.limit is not None:
        paths = paths[: args.limit]
    model = None
    tile = 160
    if not args.no_unet and args.weights.is_file():
        model, blob = load_model(args.weights)
        tile = int(blob.get("patch", 160))
        print(f"Сеть: {args.weights}", flush=True)
    elif not args.no_unet:
        print("Весов сети нет, U-Net в этом отчёте пропущен.")

    pixels = {name: {} for name in METHODS}
    counts = {name: {} for name in ("clean", *METHODS)}
    angle_errors = []
    for index, path in enumerate(paths):
        clean, nodes, gap = render_holdout(path)
        damaged = degrade(clean, np.random.default_rng(args.seed + index), gap=gap)
        pages = {
            "clean": clean,
            "otsu": otsu_page(damaged),
            "classical": restore_classical(damaged, deskew=False)[0],
        }
        if model is not None:
            pages["unet"] = restore_network(damaged, model, deskew=False, tile=tile)[0]
        for name, image in pages.items():
            add_counts(counts[name], recognition_counts(image, nodes))
            if name == "clean":
                continue
            scores = pixel_scores(image, clean)
            scores["psnr"] = psnr(image, clean)
            accumulate(pixels[name], scores)
        for angle in (3.0, -2.5):
            rotated = _rotate(damaged, angle, expand=False)
            angle_errors.append(abs(estimate_skew(rotated) + angle))
        print(f"{path.name}", flush=True)

    print()
    print(f"Пиксели против чистой страницы, писатели 41–50, синтетическая порча, зерно {args.seed}")
    report_pixels("до очистки, Оцу", pixels["otsu"])
    report_pixels("классика", pixels["classical"])
    report_pixels("U-Net", pixels["unet"])
    print()
    print("Этап 2, те же страницы: станы и знаки. Пороги page_detect не менялись.")
    report_recognition("чистая страница", counts["clean"])
    report_recognition("до очистки, Оцу", counts["otsu"])
    report_recognition("после классики", counts["classical"])
    report_recognition("после U-Net", counts["unet"])
    if angle_errors:
        mae = float(np.mean(angle_errors))
        worst = float(np.max(angle_errors))
        print()
        print(f"Наклон, {len(angle_errors)} поворотов на ±2.5° и +3°: средняя ошибка {mae:.3f}°, худшая {worst:.3f}°")
    print()
    eval_dibco(model, tile)


if __name__ == "__main__":
    main()
