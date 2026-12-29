"""Compares the stock COCO model with the fine-tuned one on the validation set, the way Frigate uses them.

The stock model has 80 COCO classes, so its predictions are mapped to dataset classes by name, with
bus and truck counted as car like the Frigate labelmap does. Both models run the raw head with
class-agnostic NMS at IoU 0.4, matching Frigate's yolo-generic post-processing.

Two kinds of results:
- mAP over the whole validation set,
- Frigate-style person counts at score thresholds (min_score 0.5, threshold 0.7): correct detections,
  false persons and missed persons, split by image kind.

Example:
    uv run compare.py --base yolo26l.pt --new out/yolo26l_ft.pt
"""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml
from ultralytics import YOLO
from ultralytics.utils.metrics import ap_per_class, box_iou

import torch

ROOT = Path(__file__).resolve().parent
COCO_ALIASES = {"bus": "car", "truck": "car"}
IOU_THRESHOLDS = np.linspace(0.5, 0.95, 10)
GROUPS = {
    "full": "pełne klatki",
    "o": "regiony z obiektami",
    "b": "regiony tła",
    "f": "regiony fałszywych detekcji",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", default=str(ROOT / "yolo26l.pt"), help="Model currently running in Frigate")
    parser.add_argument("--new", default=str(ROOT / "out" / "yolo26l_ft.pt"), help="Fine-tuned model")
    parser.add_argument("--data", type=Path, default=ROOT / "dataset" / "dataset_regions.yaml")
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--device", default="0")
    parser.add_argument("--thresholds", type=float, nargs="+", default=[0.5, 0.7])
    parser.add_argument("--show-false", type=Path, help="Save a grid of false persons of the fine-tuned model")
    return parser.parse_args()


def image_group(path: Path) -> str:
    if "regions" not in path.parts:
        return "full"
    return path.stem.rsplit("_", 1)[-1][0]


def load_split(data: dict, root: Path, split: str) -> list[Path]:
    dirs = data[split] if isinstance(data[split], list) else [data[split]]
    return sorted(p for d in dirs for p in (root / d).glob("*.jpg"))


def load_targets(image: Path) -> tuple[np.ndarray, np.ndarray]:
    """Ground truth as (classes, normalized xyxy boxes)."""
    label = Path(str(image).replace("/images/", "/labels/")).with_suffix(".txt")
    rows = [list(map(float, line.split())) for line in label.read_text().splitlines() if line.strip()]
    if not rows:
        return np.zeros(0, dtype=int), np.zeros((0, 4))
    arr = np.array(rows)
    xc, yc, w, h = arr[:, 1], arr[:, 2], arr[:, 3], arr[:, 4]
    return arr[:, 0].astype(int), np.stack([xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2], axis=1)


def predict(model: YOLO, images: list[Path], class_map: dict[int, int], args: argparse.Namespace) -> dict:
    """Predictions per image as (classes, scores, normalized xyxy boxes), mapped to dataset classes."""
    out = {}
    for start in range(0, len(images), 16):
        chunk = images[start : start + 16]
        results = model.predict(
            [str(p) for p in chunk],
            imgsz=args.imgsz,
            device=args.device,
            conf=0.001,
            iou=0.4,
            agnostic_nms=True,
            max_det=100,
            verbose=False,
        )
        for image, result in zip(chunk, results):
            classes = result.boxes.cls.cpu().numpy().astype(int)
            keep = np.array([c in class_map for c in classes], dtype=bool)
            out[image] = (
                np.array([class_map[c] for c in classes[keep]], dtype=int),
                result.boxes.conf.cpu().numpy()[keep],
                result.boxes.xyxyn.cpu().numpy()[keep],
            )
    return out


def match(pred_cls, pred_boxes, gt_cls, gt_boxes) -> np.ndarray:
    """True-positive matrix (n_pred, 10) for IoU 0.5:0.95, greedy by IoU like ultralytics validation."""
    correct = np.zeros((len(pred_cls), len(IOU_THRESHOLDS)), dtype=bool)
    if not len(pred_cls) or not len(gt_cls):
        return correct
    iou = box_iou(torch.tensor(gt_boxes), torch.tensor(pred_boxes)).numpy()
    iou = iou * (gt_cls[:, None] == pred_cls[None, :])
    for i, threshold in enumerate(IOU_THRESHOLDS):
        gt_idx, pred_idx = np.nonzero(iou >= threshold)
        if not len(gt_idx):
            continue
        pairs = np.stack([gt_idx, pred_idx, iou[gt_idx, pred_idx]], axis=1)
        pairs = pairs[pairs[:, 2].argsort()[::-1]]
        pairs = pairs[np.unique(pairs[:, 1], return_index=True)[1]]
        pairs = pairs[np.unique(pairs[:, 0], return_index=True)[1]]
        correct[pairs[:, 1].astype(int), i] = True
    return correct


def evaluate(predictions: dict, targets: dict, names: list[str], person: int, thresholds: list[float]) -> dict:
    tps, confs, pred_classes, target_classes = [], [], [], []
    counts = defaultdict(lambda: defaultdict(int))

    for image, (gt_cls, gt_boxes) in targets.items():
        pred_cls, scores, boxes = predictions[image]
        order = scores.argsort()[::-1]
        pred_cls, scores, boxes = pred_cls[order], scores[order], boxes[order]
        correct = match(pred_cls, boxes, gt_cls, gt_boxes)
        tps.append(correct)
        confs.append(scores)
        pred_classes.append(pred_cls)
        target_classes.append(gt_cls)

        group = image_group(image)
        gt_persons = int((gt_cls == person).sum())
        for threshold in thresholds:
            selected = (pred_cls == person) & (scores >= threshold)
            hits = int(correct[selected, 0].sum())
            false = int(selected.sum()) - hits
            for key in (group, "all"):
                counts[(key, threshold)]["gt"] += gt_persons
                counts[(key, threshold)]["tp"] += hits
                counts[(key, threshold)]["fp"] += false
                counts[(key, threshold)]["fn"] += gt_persons - hits
                counts[(key, threshold)]["images_fp"] += int(false > 0)
                counts[(key, threshold)]["images"] += 1

    _, _, p, r, _, ap, classes, *_ = ap_per_class(
        np.concatenate(tps), np.concatenate(confs), np.concatenate(pred_classes), np.concatenate(target_classes)
    )
    per_class = {names[c]: (p[i], r[i], ap[i, 0], ap[i].mean()) for i, c in enumerate(classes)}
    return {"map": per_class, "counts": counts}


def save_false_persons(predictions: dict, targets: dict, person: int, threshold: float, path: Path) -> None:
    """Draw every false person at the lowest threshold: red = prediction, green = ground truth."""
    import cv2

    tiles = []
    for image, (gt_cls, gt_boxes) in targets.items():
        pred_cls, scores, boxes = predictions[image]
        order = scores.argsort()[::-1]
        pred_cls, scores, boxes = pred_cls[order], scores[order], boxes[order]
        correct = match(pred_cls, boxes, gt_cls, gt_boxes)[:, 0]
        false = np.nonzero((pred_cls == person) & (scores >= threshold) & ~correct)[0]
        if not len(false):
            continue
        frame = cv2.imread(str(image))
        h, w = frame.shape[:2]
        for box in gt_boxes:
            cv2.rectangle(frame, (int(box[0] * w), int(box[1] * h)), (int(box[2] * w), int(box[3] * h)), (0, 200, 0), max(1, w // 300))
        for i in false:
            x1, y1, x2, y2 = (boxes[i] * [w, h, w, h]).astype(int)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), max(2, w // 200))
            cv2.putText(frame, f"{scores[i]:.2f}", (x1, max(15, y1 - 5)), 0, max(0.5, w / 1000), (0, 0, 255), 2)
        tile = cv2.resize(frame, (480, int(480 * h / w)))
        tile = cv2.copyMakeBorder(tile, 0, max(0, 480 - tile.shape[0]), 0, 0, cv2.BORDER_CONSTANT)[:480]
        cv2.putText(tile, image.stem[-30:], (5, 470), 0, 0.45, (255, 255, 255), 1)
        tiles.append(tile)
    if not tiles:
        return
    count = len(tiles)
    while len(tiles) % 4:
        tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(str(path), np.vstack([np.hstack(tiles[i : i + 4]) for i in range(0, len(tiles), 4)]))
    print(f"Fałszywe osoby ({count} obrazów): {path}")


def main() -> None:
    args = parse_args()
    data = yaml.safe_load(args.data.read_text())
    names = [data["names"][i] for i in sorted(data["names"])]
    person = names.index("person")
    root = args.data.parent

    val_images = load_split(data, root, "val")
    # false-positive regions from train were seen during training, reported separately as a sanity check
    seen_fp = [p for p in load_split(data, root, "train") if image_group(p) == "f"]
    targets = {p: load_targets(p) for p in val_images + seen_fp}

    reports = {}
    for label, weights in (("bazowy", args.base), ("douczony", args.new)):
        model = YOLO(weights)
        class_map = {
            index: names.index(COCO_ALIASES.get(name, name))
            for index, name in model.names.items()
            if COCO_ALIASES.get(name, name) in names
        }
        predictions = predict(model, val_images + seen_fp, class_map, args)
        if label == "douczony" and args.show_false:
            save_false_persons(predictions, {p: targets[p] for p in val_images}, person, min(args.thresholds), args.show_false)
        reports[label] = (
            evaluate(predictions, {p: targets[p] for p in val_images}, names, person, args.thresholds),
            evaluate(predictions, {p: targets[p] for p in seen_fp}, names, person, args.thresholds) if seen_fp else None,
        )

    print(f"\nZbiór walidacyjny: {len(val_images)} obrazów; regiony fałszywych detekcji z train: {len(seen_fp)}")
    print("\n== mAP (val) ==")
    print(f"{'klasa':8} {'model':9} {'P':>6} {'R':>6} {'mAP50':>7} {'mAP50-95':>9}")
    for name in names:
        for label, (report, _) in reports.items():
            if name in report["map"]:
                p, r, map50, map5095 = report["map"][name]
                print(f"{name:8} {label:9} {p:6.3f} {r:6.3f} {map50:7.3f} {map5095:9.3f}")

    for threshold in args.thresholds:
        print(f"\n== person przy wyniku >= {threshold} (val) ==")
        print(f"{'grupa':30} {'model':9} {'obrazy':>6} {'osoby':>6} {'trafione':>8} {'fałszywe':>8} {'pominięte':>9} {'obrazy z fałszywą':>17}")
        for group in ("all", *GROUPS):
            for label, (report, _) in reports.items():
                c = report["counts"].get((group, threshold))
                if not c:
                    continue
                print(
                    f"{GROUPS.get(group, 'wszystko'):30} {label:9} {c['images']:6} {c['gt']:6} {c['tp']:8} "
                    f"{c['fp']:8} {c['fn']:9} {c['images_fp']:17}"
                )

    if seen_fp:
        print("\n== regiony fałszywych detekcji z train (model je widział, tylko kontrola) ==")
        for threshold in args.thresholds:
            for label, (_, seen) in reports.items():
                c = seen["counts"][("f", threshold)]
                print(f">= {threshold} {label:9} fałszywe osoby: {c['fp']} na {c['images']} regionach")


if __name__ == "__main__":
    main()
