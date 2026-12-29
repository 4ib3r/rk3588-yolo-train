# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["ultralytics", "openvino>=2024.0.0"]
# ///
"""Wstępne etykietowanie pobranych klatek dużym modelem YOLO.

Frigate zapisuje w zdarzeniu tylko jeden obiekt, więc etykiety z `grab_frames.py`
są niekompletne. Ten skrypt przepuszcza wszystkie klatki przez duży model
(domyślnie yolo11x w wysokiej rozdzielczości) i nadpisuje etykiety kompletem
wykrytych obiektów. Oryginalne etykiety z Frigate lądują w `labels_frigate/`.

To nadal tylko punkt startowy: model pomyli się w nocy, na obiektach częściowo
zasłoniętych i przy dużym oddaleniu. Wynik trzeba przejrzeć w labelImg.

Przykład:
    uv run prelabel.py --dataset dataset --imgsz 1280
    uv run prelabel.py --dataset dataset --imgsz 1280 --device intel:gpu

    # tylko klatki dopisane przez grab_frames.py od ostatniego uruchomienia
    uv run prelabel.py --dataset dataset --device intel:gpu --only-new

Dla zdarzeń zgłoszonych we Frigate jako fałszywe detekcje ramka modelu pokrywająca
się z tą detekcją jest pomijana, a pozostałe obiekty w kadrze są oznaczane normalnie.
"""

import argparse
import json
import shutil
from pathlib import Path

from ultralytics import YOLO

# Nazwy klas COCO mapowane na klasy zbioru. Odwzorowuje labelmap z Frigate,
# gdzie bus i truck są zliczane jako car.
ALIASES = {
    "bus": "car",
    "truck": "car",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("dataset"))
    parser.add_argument("--model", default="yolo11x.pt", help="Model do wstępnego etykietowania")
    parser.add_argument("--conf", type=float, default=0.25, help="Próg pewności")
    parser.add_argument("--imgsz", type=int, default=1280, help="Rozdzielczość inferencji")
    parser.add_argument(
        "--device",
        default=None,
        help="Urządzenie ultralytics (np. 'cpu', '0', 'intel:gpu'); domyślnie auto. "
        "'intel:*' eksportuje model do OpenVINO przy pierwszym uruchomieniu",
    )
    parser.add_argument(
        "--batch", type=int, default=1, help="Liczba klatek przetwarzanych naraz (więcej = więcej RAM)"
    )
    parser.add_argument(
        "--only-new",
        action="store_true",
        help="Tylko klatki z 'prelabeled: false' w meta.jsonl; pozostałe etykiety zostają nietknięte",
    )
    return parser.parse_args()


def overlap(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    """IoU of two (x1, y1, x2, y2) boxes."""
    inter_w = min(a[2], b[2]) - max(a[0], b[0])
    inter_h = min(a[3], b[3]) - max(a[1], b[1])
    if inter_w <= 0 or inter_h <= 0:
        return 0.0
    inter = inter_w * inter_h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def load_meta(dataset: Path) -> list[dict]:
    meta_path = dataset / "meta.jsonl"
    if not meta_path.exists():
        return []
    return [json.loads(line) for line in meta_path.read_text().splitlines() if line.strip()]


def load_model(weights: str, device: str | None, imgsz: int) -> YOLO:
    if not (device or "").startswith("intel") or not weights.endswith(".pt"):
        return YOLO(weights)

    # Intel devices run through OpenVINO, which needs the model exported for a given input size.
    export_dir = Path(weights).with_name(f"{Path(weights).stem}_{imgsz}_openvino_model")

    if not export_dir.exists():
        print(f"Eksport {weights} do OpenVINO ({imgsz}px, FP16): {export_dir}")
        exported = YOLO(weights).export(format="openvino", imgsz=imgsz, half=True, dynamic=True)
        Path(exported).rename(export_dir)

    return YOLO(str(export_dir), task="detect")


def main() -> None:
    args = parse_args()

    classes = (args.dataset / "classes.txt").read_text().split()
    class_ids = {name: index for index, name in enumerate(classes)}
    print(f"Klasy zbioru: {classes}")

    backup_dir = args.dataset / "labels_frigate"

    if not backup_dir.exists():
        shutil.copytree(args.dataset / "labels", backup_dir)
        print(f"Kopia etykiet z Frigate: {backup_dir}")

    meta = load_meta(args.dataset)
    meta_by_stem = {Path(entry["file"]).stem: entry for entry in meta}
    model = load_model(args.model, args.device, args.imgsz)
    written = 0
    boxes_total = 0
    dropped_false = 0

    for split in ("train", "val"):
        image_dir = args.dataset / "images" / split
        label_dir = args.dataset / "labels" / split

        if not image_dir.exists():
            continue

        images = sorted(image_dir.glob("*.jpg"))
        if args.only_new:
            images = [p for p in images if meta_by_stem.get(p.stem, {}).get("prelabeled") is False]
        print(f"{split}: {len(images)} klatek")

        for start in range(0, len(images), args.batch):
            chunk = images[start : start + args.batch]
            # Ultralytics loads a list source into memory and infers it as one batch,
            # so the list is kept to a small chunk instead of the whole split.
            results = model.predict(
                source=[str(p) for p in chunk],
                conf=args.conf,
                imgsz=args.imgsz,
                device=args.device,
                verbose=False,
            )

            for image_path, result in zip(chunk, results):
                lines = []
                entry = meta_by_stem.get(image_path.stem, {})
                false_box = None
                if entry.get("false_positive") and entry.get("box"):
                    # Frigate stores (x, y, w, h); the detection it reported must not become a label
                    x, y, w, h = entry["box"]
                    false_box = (x, y, x + w, y + h)

                for box in result.boxes:
                    name = result.names[int(box.cls)]
                    name = ALIASES.get(name, name)

                    if name not in class_ids:
                        continue

                    x_center, y_center, width, height = box.xywhn[0].tolist()
                    corners = (x_center - width / 2, y_center - height / 2, x_center + width / 2, y_center + height / 2)
                    if false_box and name == entry["label"] and overlap(corners, false_box) > 0.3:
                        dropped_false += 1
                        continue

                    lines.append(
                        f"{class_ids[name]} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}"
                    )

                (label_dir / f"{image_path.stem}.txt").write_text(
                    "\n".join(lines) + ("\n" if lines else "")
                )
                written += 1
                boxes_total += len(lines)
                if entry:
                    entry["prelabeled"] = True

            done = start + len(chunk)

            if done // 50 > start // 50 or done == len(images):
                print(f"  {split}: {done}/{len(images)}", flush=True)

    if meta:
        (args.dataset / "meta.jsonl").write_text("".join(json.dumps(entry) + "\n" for entry in meta))

    print(f"\nZaktualizowano {written} plików etykiet, łącznie {boxes_total} ramek")
    if dropped_false:
        print(f"Pominięto {dropped_false} ramek pokrywających się ze zgłoszonymi fałszywymi detekcjami")
    print("Przejrzyj wynik w labelImg przed treningiem.")


if __name__ == "__main__":
    main()
