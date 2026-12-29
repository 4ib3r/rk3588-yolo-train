# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["rknn-toolkit2==2.3.2", "onnx==1.16.1", "setuptools<81", "opencv-python-headless"]
# ///
"""Compares models as Frigate runs them: fp32 ONNX versus the hybrid RKNN build in the simulator.

For every model the script runs the ONNX in full precision (onnxruntime) and the hybrid-quantized
build from hybrid.py in the rknn-toolkit2 x86 simulator. Both go through a port of Frigate's
yolo-generic post-processing (score > 0.4, class-agnostic NMS at IoU 0.4, at most 20 detections),
so the difference between the two columns is the effect of quantization alone.

Only 320x320 regions from make_regions.py are used, because Frigate never feeds a whole frame:
validation regions with objects (o), background (b) and false detections reported through
Frigate+ (f), plus the false-detection regions from train, which the fine-tuned model has seen.

Run it in a working directory holding <model>.onnx files and the calibration list:
    uv run sim_compare.py yolo26l yolo26l_ft --dataset ../dataset --calib calib.txt

--export saves the exact build that was tested, ready for Frigate:
    uv run sim_compare.py yolo26l yolo26l_ft --export yolo26l_ft --export-dir ../models
"""

import argparse
import ast
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hybrid import build_hybrid  # noqa: E402

COCO_ALIASES = {"bus": "car", "truck": "car"}
GROUPS = {
    "o": "regiony z obiektami (val)",
    "b": "regiony tła (val)",
    "f": "fałszywe detekcje (val)",
    "f_train": "fałszywe detekcje (train, widziane)",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("models", nargs="+", help="Basenames of exported ONNX files")
    parser.add_argument("--dataset", type=Path, default=Path("dataset"))
    parser.add_argument("--calib", default="calib.txt", help="Calibration list for the hybrid build")
    parser.add_argument("--thresholds", type=float, nargs="+", default=[0.5, 0.7])
    parser.add_argument("--export", nargs="*", default=[], help="Models whose tested RKNN build is saved")
    parser.add_argument("--export-dir", type=Path, default=Path("."), help="Where exported .rknn files go")
    return parser.parse_args()


def frigate_post_process(output: np.ndarray, size: int) -> np.ndarray:
    """Port of frigate.util.model.__post_process_nms_yolo, returning (class, score, x1, y1, x2, y2) normalized."""
    predictions = np.squeeze(output)
    if predictions.shape[0] < predictions.shape[1]:
        predictions = predictions.T

    scores = np.max(predictions[:, 4:], axis=1)
    predictions = predictions[scores > 0.4, :]
    scores = scores[scores > 0.4]
    class_ids = np.argmax(predictions[:, 4:], axis=1)

    xc, yc, w, h = predictions[:, 0], predictions[:, 1], predictions[:, 2], predictions[:, 3]
    boxes = np.stack([xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2], axis=1)
    xywh = boxes.copy()
    xywh[:, 2:] -= xywh[:, :2]
    indices = cv2.dnn.NMSBoxes(xywh.tolist(), scores.tolist(), score_threshold=0.4, nms_threshold=0.4)
    indices = np.array(indices, dtype=int).flatten()[:20]

    return np.column_stack([class_ids[indices], scores[indices], boxes[indices] / size]) if len(indices) else np.zeros((0, 6))


def load_images(dataset: Path) -> list[tuple[Path, str]]:
    images = []
    for split in ("val", "train"):
        for path in sorted((dataset / "regions" / "images" / split).glob("*.jpg")):
            kind = path.stem.rsplit("_", 1)[-1][0]
            if split == "val":
                images.append((path, kind))
            elif kind == "f":
                images.append((path, "f_train"))
    return images


def load_targets(image: Path) -> np.ndarray:
    """Ground truth rows (class, x1, y1, x2, y2) normalized."""
    label = Path(str(image).replace("/images/", "/labels/")).with_suffix(".txt")
    rows = [list(map(float, line.split())) for line in label.read_text().splitlines() if line.strip()]
    if not rows:
        return np.zeros((0, 5))
    arr = np.array(rows)
    return np.column_stack(
        [arr[:, 0], arr[:, 1] - arr[:, 3] / 2, arr[:, 2] - arr[:, 4] / 2, arr[:, 1] + arr[:, 3] / 2, arr[:, 2] + arr[:, 4] / 2]
    )


def iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = (box[2] - box[0]) * (box[3] - box[1])
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return inter / (area + areas - inter + 1e-9)


def match(detections: np.ndarray, targets: np.ndarray, class_id: int) -> tuple[np.ndarray, np.ndarray, int]:
    """Greedy IoU >= 0.5 matching for one class: (scores, is_true_positive, number of ground truth boxes)."""
    preds = detections[detections[:, 0] == class_id]
    preds = preds[preds[:, 1].argsort()[::-1]]
    gts = targets[targets[:, 0] == class_id][:, 1:]
    used = np.zeros(len(gts), dtype=bool)
    hits = np.zeros(len(preds), dtype=bool)
    for i, pred in enumerate(preds):
        if not len(gts):
            break
        overlaps = iou(pred[2:], gts)
        overlaps[used] = 0
        best = overlaps.argmax()
        if overlaps[best] >= 0.5:
            used[best] = True
            hits[i] = True
    return preds[:, 1], hits, len(gts)


def average_precision(scores: list[np.ndarray], hits: list[np.ndarray], n_gt: int) -> float:
    if not n_gt:
        return float("nan")
    scores, hits = np.concatenate(scores), np.concatenate(hits)
    order = scores.argsort()[::-1]
    tp = np.cumsum(hits[order])
    recall = tp / n_gt
    precision = tp / np.arange(1, len(tp) + 1)
    envelope = np.maximum.accumulate(precision[::-1])[::-1] if len(precision) else precision
    points = np.linspace(0, 1, 101)
    return float(np.mean([envelope[recall >= p].max() if (recall >= p).any() else 0.0 for p in points]))


def class_mapping(onnx_path: Path, dataset_names: list[str]) -> dict[int, int]:
    """Model class index -> dataset class index, by name (bus and truck count as car, like Frigate's labelmap)."""
    meta = {p.key: p.value for p in onnx.load(str(onnx_path), load_external_data=False).metadata_props}
    names = ast.literal_eval(meta["names"])
    return {
        index: dataset_names.index(COCO_ALIASES.get(name, name))
        for index, name in names.items()
        if COCO_ALIASES.get(name, name) in dataset_names
    }


def to_dataset_classes(detections: np.ndarray, mapping: dict[int, int]) -> np.ndarray:
    """Drops classes the dataset does not have after NMS, the way Frigate ignores untracked labels."""
    keep = [int(c) in mapping for c in detections[:, 0]]
    mapped = detections[keep].copy()
    mapped[:, 0] = [mapping[int(c)] for c in mapped[:, 0]]
    return mapped


def run_onnx(path: Path, images: list[tuple[Path, str]]) -> dict[Path, np.ndarray]:
    session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    out = {}
    for image, _ in images:
        rgb = cv2.cvtColor(cv2.imread(str(image)), cv2.COLOR_BGR2RGB)
        tensor = (rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
        out[image] = frigate_post_process(session.run(None, {input_name: tensor})[0], rgb.shape[0])
    return out


def run_rknn(name: str, calib: str, images: list[tuple[Path, str]], export: Path | None) -> dict[Path, np.ndarray]:
    rknn = build_hybrid(name, calib)
    if export:
        # the simulator cannot load a saved .rknn, so the tested build itself is exported
        assert rknn.export_rknn(str(export)) == 0, "export failed"
        print(f"Zapisano {export}")
    assert rknn.init_runtime() == 0, "simulator init failed"
    out = {}
    for image, _ in images:
        # Frigate feeds raw uint8 RGB NHWC; normalization happens inside the model
        rgb = cv2.cvtColor(cv2.imread(str(image)), cv2.COLOR_BGR2RGB)
        output = rknn.inference(inputs=[rgb[None]], data_format="nhwc")[0]
        out[image] = frigate_post_process(output, rgb.shape[0])
    rknn.release()
    return out


def report(label: str, detections: dict, images: list, targets: dict, names: list[str], thresholds: list[float]) -> dict:
    person = names.index("person")
    result = {"ap": {}, "counts": defaultdict(lambda: defaultdict(int)), "fp_scores": []}

    for class_id, name in enumerate(names):
        scores, hits, n_gt = [], [], 0
        for image, group in images:
            if group == "f_train":
                continue
            s, h, n = match(detections[image], targets[image], class_id)
            scores.append(s)
            hits.append(h)
            n_gt += n
        result["ap"][name] = average_precision(scores, hits, n_gt)

    for image, group in images:
        scores, hits, n_gt = match(detections[image], targets[image], person)
        for threshold in thresholds:
            selected = scores >= threshold
            c = result["counts"][(group, threshold)]
            c["images"] += 1
            c["gt"] += n_gt
            c["tp"] += int(hits[selected].sum())
            c["fp"] += int((~hits[selected]).sum())
            c["images_fp"] += int((~hits[selected]).any())
        if group in ("f", "f_train"):
            false_scores = scores[~hits]
            result["fp_scores"].append((image.stem, float(false_scores.max()) if len(false_scores) else 0.0))
    return result


def export_path(model: str, args: argparse.Namespace) -> Path | None:
    if model not in args.export:
        return None
    args.export_dir.mkdir(parents=True, exist_ok=True)
    return args.export_dir / f"{model}_320_hybrid_rk3588.rknn"


def main() -> None:
    args = parse_args()
    dataset_names = (args.dataset / "classes.txt").read_text().split()
    images = load_images(args.dataset)
    targets = {image: load_targets(image) for image, _ in images}
    print(f"Regiony: {len(images)} ({', '.join(f'{g}={sum(1 for _, k in images if k == g)}' for g in GROUPS)})")

    results = {}
    for model in args.models:
        mapping = class_mapping(Path(f"{model}.onnx"), dataset_names)
        for variant, runner in (("fp32", lambda: run_onnx(Path(f"{model}.onnx"), images)), ("rknn", lambda: run_rknn(model, args.calib, images, export_path(model, args)))):
            print(f"\n>>> {model} {variant}", flush=True)
            raw = runner()
            detections = {image: to_dataset_classes(raw[image], mapping) for image in raw}
            results[f"{model} {variant}"] = report(model, detections, images, targets, dataset_names, args.thresholds)

    width = max(len(label) for label in results) + 2
    print("\n== AP50 na regionach val (detekcje > 0.4, jak we Frigate) ==")
    print(f"{'model':{width}}" + "".join(f"{name:>9}" for name in dataset_names))
    for label, result in results.items():
        print(f"{label:{width}}" + "".join(f"{result['ap'][name]:9.3f}" for name in dataset_names))

    for threshold in args.thresholds:
        print(f"\n== person przy wyniku >= {threshold} ==")
        print(f"{'grupa':38}{'model':{width}}{'regiony':>8}{'osoby':>7}{'trafione':>9}{'fałszywe':>9}{'pominięte':>10}")
        for group, title in GROUPS.items():
            for label, result in results.items():
                c = result["counts"][(group, threshold)]
                if c["images"]:
                    print(f"{title:38}{label:{width}}{c['images']:8}{c['gt']:7}{c['tp']:9}{c['fp']:9}{c['gt'] - c['tp']:10}")

    print("\n== najwyższy wynik fałszywej osoby w regionach zgłoszonych przez Frigate+ ==")
    stems = [stem for stem, _ in next(iter(results.values()))["fp_scores"]]
    print(f"{'region':52}" + "".join(f"{label:>{width}}" for label in results))
    for i, stem in enumerate(stems):
        print(f"{stem[-50:]:52}" + "".join(f"{result['fp_scores'][i][1]:>{width}.2f}" for result in results.values()))


if __name__ == "__main__":
    main()
