# /// script
# requires-python = ">=3.11"
# dependencies = ["opencv-python-headless"]
# ///
"""Build the INT8 calibration set from the dataset images.

RKNN derives activation ranges from these frames, so they must come from the
same cameras as production traffic: matching noise, contrast and IR lighting
matter more than the number of images.
"""

import argparse
import pathlib
import random

import cv2


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="dataset")
    parser.add_argument("--out", default="calib")
    parser.add_argument("--list", default="calib.txt")
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--count", type=int, default=150)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--regions",
        action="store_true",
        help="calibrate on make_regions.py crops, the square inputs Frigate actually feeds the NPU",
    )
    args = parser.parse_args()

    # whole frames get squashed to a square, which the detector never sees in Frigate
    source_dir = pathlib.Path(args.dataset) / ("regions/images/train" if args.regions else "images/train")
    sources = sorted(source_dir.glob("*.jpg"))
    if not sources:
        raise SystemExit(f"no images in {source_dir}")

    random.Random(args.seed).shuffle(sources)
    sources = sources[: args.count]

    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    paths = []
    for index, source in enumerate(sources):
        image = cv2.imread(str(source))
        if image is None:
            continue
        resized = cv2.resize(
            image, (args.imgsz, args.imgsz), interpolation=cv2.INTER_LINEAR
        )
        destination = out_dir / f"{index:04d}.jpg"
        cv2.imwrite(str(destination), resized)
        paths.append(str(destination))

    pathlib.Path(args.list).write_text("\n".join(paths) + "\n")
    print(f"{len(paths)} calibration images -> {args.list}")


if __name__ == "__main__":
    main()
