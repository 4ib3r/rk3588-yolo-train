# /// script
# requires-python = ">=3.11"
# dependencies = ["opencv-python-headless", "numpy"]
# ///
"""Wycina z oznaczonych klatek regiony takie, jakie widzi detektor Frigate.

Frigate nie podaje modelowi całej klatki, tylko kwadratowe wycinki wokół ruchu
i śledzonych obiektów, przeskalowane do 320x320. Trening na pełnych kadrach
pokazuje modelowi obiekty i tło w zupełnie innej skali niż na produkcji. Ten
skrypt odtwarza regiony algorytmem Frigate (`calculate_region`): kwadrat o boku
max(w, h) * 2 wokół obiektu, nie mniejszy niż rozmiar modelu w rozdzielczości
strumienia detect, z czarnym wypełnieniem poza kadrem.

Dla każdej klatki powstają:
- region wokół każdego oznaczonego obiektu (z etykietami wszystkich obiektów,
  które się w nim mieszczą),
- region zapisany przez Frigate w zdarzeniu (`region` w meta.jsonl), także dla
  fałszywych detekcji, które w ten sposób stają się negatywami w skali produkcji,
- losowe regiony tła bez żadnego obiektu (`--negatives`).

Wynik trafia do `dataset/regions/` i jest budowany od nowa przy każdym
uruchomieniu, więc po poprawkach w labelImg wystarczy uruchomić skrypt ponownie.
Do treningu służy `dataset/dataset_regions.yaml` (pełne klatki + regiony).

Przykład:
    uv run make_regions.py --dataset dataset
"""

import argparse
import json
import random
import shutil
from pathlib import Path

import cv2
import numpy as np

SPLITS = ("train", "val")
KIND_SUFFIX = {"obiekty": "o", "frigate": "f", "tło": "b"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--dataset", type=Path, default=Path("dataset"))
    parser.add_argument("--size", type=int, default=320, help="Rozmiar modelu we Frigate")
    parser.add_argument(
        "--detect-height",
        type=int,
        default=720,
        help="Wysokość strumienia detect; wyznacza minimalny rozmiar regionu na klatce",
    )
    parser.add_argument(
        "--multiplier", type=float, default=2.0, help="Mnożnik regionu wokół obiektu (Frigate: 2)"
    )
    parser.add_argument(
        "--negatives", type=int, default=1, help="Losowe regiony tła na klatkę"
    )
    parser.add_argument(
        "--min-visible",
        type=float,
        default=0.25,
        help="Minimalna widoczna część ramki, żeby trafiła do etykiet regionu",
    )
    parser.add_argument(
        "--max-overlap",
        type=float,
        default=0.6,
        help="Pomijaj regiony pokrywające się (IoU) z już wyciętym regionem tej klatki",
    )
    parser.add_argument("--seed", type=int, default=1337)
    return parser.parse_args()


def calculate_region(
    frame_shape: tuple[int, int], box: tuple[float, float, float, float], min_size: float, multiplier: float
) -> tuple[int, int, int, int]:
    """Port of frigate.util.image.calculate_region, scaled to the stored frame resolution."""
    xmin, ymin, xmax, ymax = box
    size = int((max(xmax - xmin, ymax - ymin) * multiplier) // 4 * 4)
    size = max(size, int(min_size))

    x_offset = int((xmax - xmin) / 2.0 + xmin - size / 2.0)
    x_offset = 0 if x_offset < 0 else min(x_offset, max(0, frame_shape[1] - size))

    y_offset = int((ymax - ymin) / 2.0 + ymin - size / 2.0)
    y_offset = 0 if y_offset < 0 else min(y_offset, max(0, frame_shape[0] - size))

    return x_offset, y_offset, x_offset + size, y_offset + size


def iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    inter_w = min(a[2], b[2]) - max(a[0], b[0])
    inter_h = min(a[3], b[3]) - max(a[1], b[1])
    if inter_w <= 0 or inter_h <= 0:
        return 0.0
    inter = inter_w * inter_h
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union


def crop_region(image: np.ndarray, region: tuple[int, int, int, int], size: int) -> np.ndarray:
    """Crop a square region, filling the part outside the frame with black like Frigate."""
    x1, y1, x2, y2 = region
    side = x2 - x1
    canvas = np.zeros((side, side, 3), dtype=np.uint8)

    src_x1, src_y1 = max(0, x1), max(0, y1)
    src_x2, src_y2 = min(image.shape[1], x2), min(image.shape[0], y2)
    canvas[src_y1 - y1 : src_y2 - y1, src_x1 - x1 : src_x2 - x1] = image[src_y1:src_y2, src_x1:src_x2]

    return cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA)


def region_labels(
    boxes: list[tuple[int, tuple[float, float, float, float]]],
    region: tuple[int, int, int, int],
    min_visible: float,
) -> list[str] | None:
    """YOLO lines for boxes inside the region, or None when a box is cut too ambiguously."""
    x1, y1, x2, y2 = region
    side = x2 - x1
    lines = []

    for class_id, (bx1, by1, bx2, by2) in boxes:
        ix1, iy1, ix2, iy2 = max(bx1, x1), max(by1, y1), min(bx2, x2), min(by2, y2)
        if ix2 <= ix1 or iy2 <= iy1:
            continue

        visible = (ix2 - ix1) * (iy2 - iy1) / ((bx2 - bx1) * (by2 - by1))
        if visible < min_visible:
            # a sliver of an object is neither a clear positive nor background
            if visible > 0.05:
                return None
            continue

        lines.append(
            f"{class_id} {((ix1 + ix2) / 2 - x1) / side:.6f} {((iy1 + iy2) / 2 - y1) / side:.6f} "
            f"{(ix2 - ix1) / side:.6f} {(iy2 - iy1) / side:.6f}"
        )

    return lines


def random_background(
    frame_shape: tuple[int, int],
    boxes: list[tuple[int, tuple[float, float, float, float]]],
    min_size: float,
    rng: random.Random,
) -> tuple[int, int, int, int] | None:
    height, width = frame_shape
    for _ in range(30):
        side = int(min(rng.uniform(min_size, min_size * 2), height, width))
        x1 = rng.randint(0, width - side)
        y1 = rng.randint(0, height - side)
        region = (x1, y1, x1 + side, y1 + side)
        if all(iou(region, tuple(map(int, box))) == 0 for _, box in boxes):
            return region
    return None


def load_meta(dataset: Path) -> dict[str, dict]:
    meta_path = dataset / "meta.jsonl"
    if not meta_path.exists():
        return {}
    entries = (json.loads(line) for line in meta_path.read_text().splitlines() if line.strip())
    return {Path(entry["file"]).stem: entry for entry in entries}


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)
    classes = (args.dataset / "classes.txt").read_text().split()
    meta = load_meta(args.dataset)

    out_root = args.dataset / "regions"
    if out_root.exists():
        shutil.rmtree(out_root)

    for split in SPLITS:
        image_dir = args.dataset / "images" / split
        out_images = out_root / "images" / split
        out_labels = out_root / "labels" / split
        out_images.mkdir(parents=True)
        out_labels.mkdir(parents=True)
        shutil.copy(args.dataset / "classes.txt", out_labels / "classes.txt")

        counts = {"obiekty": 0, "frigate": 0, "tło": 0, "pominięte": 0}

        for image_path in sorted(image_dir.glob("*.jpg")):
            image = cv2.imread(str(image_path))
            if image is None:
                continue

            height, width = image.shape[:2]
            min_size = args.size * height / args.detect_height
            label_path = args.dataset / "labels" / split / f"{image_path.stem}.txt"

            boxes = []
            for line in label_path.read_text().splitlines() if label_path.exists() else []:
                class_id, xc, yc, bw, bh = line.split()
                xc, yc, bw, bh = float(xc) * width, float(yc) * height, float(bw) * width, float(bh) * height
                boxes.append((int(class_id), (xc - bw / 2, yc - bh / 2, xc + bw / 2, yc + bh / 2)))

            candidates = [
                ("obiekty", calculate_region((height, width), box, min_size, args.multiplier))
                for _, box in boxes
            ]

            # the region Frigate actually ran the detector on, false positives included
            entry = meta.get(image_path.stem, {})
            if entry.get("region"):
                rx, ry, rw, rh = entry["region"]
                # square in detect pixels, but relative coordinates round to off-by-one sides
                side = round(max(rw * width, rh * height))
                x1, y1 = int(rx * width), int(ry * height)
                candidates.append(("frigate", (x1, y1, x1 + side, y1 + side)))

            for _ in range(args.negatives):
                region = random_background((height, width), boxes, min_size, rng)
                if region:
                    candidates.append(("tło", region))

            kept: list[tuple[int, int, int, int]] = []
            for kind, region in candidates:
                if region[2] - region[0] < 8 or any(iou(region, other) > args.max_overlap for other in kept):
                    continue

                lines = region_labels(boxes, region, args.min_visible)
                if lines is None:
                    counts["pominięte"] += 1
                    continue

                # the suffix tells the region kind apart: o = object, f = Frigate event, b = background
                name = f"{image_path.stem}_{KIND_SUFFIX[kind]}{len(kept)}"
                cv2.imwrite(str(out_images / f"{name}.jpg"), crop_region(image, region, args.size), [cv2.IMWRITE_JPEG_QUALITY, 95])
                (out_labels / f"{name}.txt").write_text("".join(f"{line}\n" for line in lines))
                kept.append(region)
                counts[kind] += 1

        print(f"{split}: " + ", ".join(f"{kind} {count}" for kind, count in counts.items()))

    names = "".join(f"  {index}: {name}\n" for index, name in enumerate(classes))
    (args.dataset / "dataset_regions.yaml").write_text(
        "train:\n  - images/train\n  - regions/images/train\n"
        "val:\n  - images/val\n  - regions/images/val\n"
        f"names:\n{names}"
    )
    print(f"Zbiór do treningu: {args.dataset / 'dataset_regions.yaml'}")


if __name__ == "__main__":
    main()
