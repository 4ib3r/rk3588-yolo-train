# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["ultralytics", "onnx"]
# ///
"""Export an Ultralytics model to ONNX with Frigate's single raw output."""

import argparse

import onnx
from ultralytics import YOLO

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("model", help="Ultralytics model name, e.g. yolo11l or yolo26l")
parser.add_argument("--imgsz", type=int, default=320)
args = parser.parse_args()

name, imgsz = args.model, args.imgsz
model = YOLO(f"{name}.pt")

# YOLO26 bakes top-k selection into the graph and emits (1, 300, 6). Frigate's
# yolo-generic decoder needs the raw (1, 4+nc, N) tensor instead.
if getattr(model.model, "end2end", False):
    model.model.end2end = False
    model.model.model[-1].end2end = False

path = model.export(format="onnx", imgsz=imgsz, opset=19, simplify=True, nms=False)

shapes = [
    [d.dim_value for d in o.type.tensor_type.shape.dim] for o in onnx.load(path).graph.output
]
if len(shapes) != 1 or len(shapes[0]) != 3 or shapes[0][1] < 5:
    raise SystemExit(f"unusable output shape for yolo-generic: {shapes}")
print(f"OK {path} {shapes[0]}")
