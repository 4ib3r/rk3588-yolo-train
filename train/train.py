"""Gentle fine-tuning of YOLO26 on Frigate camera frames, on the local Radeon iGPU.

Same settings as finetune_yolo26.ipynb: frozen backbone, explicit AdamW with a low
learning rate, no mosaic or mixup. The best weights are copied to out/<name>.pt,
ready for export_onnx.py and hybrid.py on the workstation.

Example:
    uv run train.py --data dataset/dataset_regions.yaml
"""

import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="yolo26l.pt", help="Starting weights (the model running in Frigate)")
    parser.add_argument("--data", type=Path, default=ROOT / "dataset" / "dataset_regions.yaml")
    parser.add_argument("--name", default="yolo26l_ft", help="Run name, also the output file name")
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--freeze", type=int, default=10, help="Number of frozen layers; 10 freezes 0-9, the last YOLO26 backbone layer (10) still trains")
    parser.add_argument("--lr0", type=float, default=0.0005)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--device", default="0")
    parser.add_argument("--fraction", type=float, default=1.0, help="Part of train set to use (smoke tests)")
    parser.add_argument("--resume", action="store_true", help="Continue the interrupted run with this name")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    project = ROOT / "runs"
    last = project / args.name / "weights" / "last.pt"

    if args.resume:
        model = YOLO(last)
        model.train(resume=True)
    else:
        model = YOLO(args.model)
        model.train(
            data=str(args.data),
            imgsz=args.imgsz,
            epochs=args.epochs,
            patience=args.patience,
            batch=args.batch,
            device=args.device,
            workers=args.workers,
            fraction=args.fraction,
            cache="ram",
            seed=0,
            # gentle fine-tuning
            freeze=args.freeze,
            optimizer="AdamW",
            lr0=args.lr0,
            lrf=0.1,
            cos_lr=True,
            warmup_epochs=2,
            warmup_bias_lr=0.0,  # default 0.1 is meant for SGD and would blow up AdamW biases
            # augmentations for fixed cameras; regions already carry the production scale
            mosaic=0.0,
            close_mosaic=0,
            mixup=0.0,
            copy_paste=0.0,
            degrees=0.0,
            scale=0.3,
            translate=0.1,
            fliplr=0.5,
            hsv_h=0.01,
            hsv_s=0.5,
            hsv_v=0.3,
            project=str(project),
            name=args.name,
            exist_ok=True,
        )

    save_dir = Path(model.trainer.save_dir)
    best = YOLO(save_dir / "weights" / "best.pt")
    metrics = best.val(
        data=str(args.data),
        imgsz=args.imgsz,
        split="val",
        device=args.device,
        plots=True,
        project=str(save_dir),
        name="val",
        exist_ok=True,
    )

    classes = list(metrics.box.ap_class_index)
    for index, name in best.names.items():
        if index in classes:
            precision, recall, map50, map50_95 = metrics.class_result(classes.index(index))
            print(f"{name:8} P={precision:.3f} R={recall:.3f} mAP50={map50:.3f} mAP50-95={map50_95:.3f}")

    out = ROOT / "out" / f"{args.name}.pt"
    out.parent.mkdir(exist_ok=True)
    shutil.copy(save_dir / "weights" / "best.pt", out)
    print(f"Best weights: {out}")


if __name__ == "__main__":
    main()
