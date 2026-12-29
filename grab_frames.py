# /// script
# requires-python = ">=3.11"
# dependencies = ["httpx"]
# ///
"""Pobiera losowe klatki detekcji z Frigate i buduje z nich szkielet zbioru YOLO.

Klatki są dobierane w sposób zrównoważony: po kamerach, etykietach i porach doby,
żeby w zbiorze znalazły się zarówno sceny dzienne, jak i nocne (IR).

Dla każdej klatki zapisywana jest wstępna etykieta wyliczona z pola `data.box`
zdarzenia Frigate. UWAGA: to tylko jeden obiekt na klatkę (ten, który wywołał
zdarzenie). Etykiety trzeba uzupełnić skryptem `prelabel.py` i poprawić ręcznie.

Skrypt domyślnie dopisuje klatki do istniejącego zbioru: zdarzenia pobrane
wcześniej są pomijane, a kolejność klas w `classes.txt` zostaje zachowana, żeby
nie unieważnić już poprawionych etykiet.

Przykłady:
    # pierwsze zebranie zbioru z ostatnich 60 dni
    uv run grab_frames.py --per-camera 60 --days 60

    # dozbieranie klatek zimowych do istniejącego zbioru
    uv run grab_frames.py --after 2026-12-01 --before 2027-03-01 --per-camera 40

    # same sceny nocne
    uv run grab_frames.py --after 2026-11-01 --time-range 22:00,05:00 --per-camera 30

    # zdarzenia ocenione w Frigate przyciskiem "Wyślij do Frigate+"
    uv run grab_frames.py --submitted --days 10
"""

import argparse
import json
import os
import random
import sys
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

import httpx

MOMENT_FORMATS = ("%Y-%m-%d", "%Y-%m-%d %H:%M", "%Y-%m-%dT%H:%M", "%Y-%m-%d %H:%M:%S")


def parse_moment(value: str) -> float:
    """Zamienia 'YYYY-MM-DD', 'YYYY-MM-DD HH:MM' albo epoch na znacznik czasu."""
    try:
        return float(value)
    except ValueError:
        pass

    for fmt in MOMENT_FORMATS:
        try:
            return datetime.strptime(value, fmt).timestamp()
        except ValueError:
            continue

    raise argparse.ArgumentTypeError(
        f"Nie rozpoznano daty {value!r}. Użyj 'YYYY-MM-DD', 'YYYY-MM-DD HH:MM' albo epoch"
    )


def local_timezone() -> str:
    try:
        return Path("/etc/timezone").read_text().strip() or "utc"
    except OSError:
        return "utc"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--url",
        default=os.environ.get("FRIGATE_URL", "http://frigate.local:5000"),
        help="Adres Frigate (domyślnie zmienna FRIGATE_URL)",
    )
    parser.add_argument("--out", type=Path, default=Path("dataset"), help="Katalog zbioru")
    parser.add_argument("--per-camera", type=int, default=50, help="Ile nowych klatek na kamerę")

    window = parser.add_argument_group("zakres czasu")
    window.add_argument(
        "--days",
        type=int,
        default=30,
        help="Ile dni wstecz od teraz (ignorowane, gdy podano --after)",
    )
    window.add_argument(
        "--after", type=parse_moment, default=None, help="Początek zakresu, np. 2026-12-01"
    )
    window.add_argument(
        "--before", type=parse_moment, default=None, help="Koniec zakresu, np. 2027-03-01"
    )
    window.add_argument(
        "--time-range",
        default=None,
        metavar="OD,DO",
        help="Godziny doby, np. '22:00,05:00' żeby zebrać tylko sceny nocne",
    )
    window.add_argument(
        "--timezone",
        default=local_timezone(),
        help="Strefa czasowa dla --time-range (domyślnie strefa systemu)",
    )

    parser.add_argument(
        "--labels",
        default="person,car,dog,cat,bicycle,motorcycle",
        help="Etykiety do pobrania, po przecinku (albo 'all')",
    )
    parser.add_argument(
        "--cameras", default="all", help="Kamery do pobrania, po przecinku (albo 'all')"
    )
    parser.add_argument(
        "--min-gap",
        type=int,
        default=180,
        help="Minimalny odstęp w sekundach między dwoma zdarzeniami z tej samej kamery",
    )
    parser.add_argument("--val-split", type=float, default=0.2, help="Udział zbioru walidacyjnego")
    parser.add_argument("--pool", type=int, default=4000, help="Ile zdarzeń pobrać do losowania")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument(
        "--submitted",
        action="store_true",
        help="Pobierz wszystkie zdarzenia ocenione przez 'Wyślij do Frigate+' zamiast losowania. "
        "Fałszywe detekcje dostają pustą etykietę",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Zbuduj zbiór od zera zamiast dopisywać do istniejącego",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Pokaż, co zostałoby pobrane, bez zapisywania plików",
    )
    parser.add_argument(
        "--header",
        action="append",
        default=[],
        metavar="NAZWA:WARTOŚĆ",
        help="Dodatkowy nagłówek HTTP (np. gdy Frigate stoi za proxy z autoryzacją)",
    )
    return parser.parse_args()


def build_headers(raw_headers: list[str]) -> dict[str, str]:
    headers = {}

    for item in raw_headers:
        name, _, value = item.partition(":")
        if not value:
            sys.exit(f"Nieprawidłowy nagłówek: {item!r}, oczekiwano formatu 'Nazwa: wartość'")

        headers[name.strip()] = value.strip()

    return headers


def resolve_window(args: argparse.Namespace) -> tuple[float, float]:
    """Ustala zakres czasu: jawne --after/--before mają pierwszeństwo przed --days."""
    before = args.before if args.before is not None else datetime.now().timestamp()

    if args.after is not None:
        after = args.after
    else:
        after = (datetime.fromtimestamp(before) - timedelta(days=args.days)).timestamp()

    if after >= before:
        sys.exit("Początek zakresu musi być wcześniejszy niż koniec")

    return after, before


def fetch_events(client: httpx.Client, args: argparse.Namespace) -> list[dict]:
    """Pobiera pulę zakończonych zdarzeń ze snapshotami."""
    after, before = resolve_window(args)
    params = {
        "cameras": args.cameras,
        "labels": args.labels,
        "limit": args.pool,
        "after": after,
        "before": before,
        "has_snapshot": 1,
        "in_progress": 0,
        "include_thumbnails": 0,
    }

    if args.submitted:
        params["is_submitted"] = 1

    if args.time_range:
        params["time_range"] = args.time_range
        params["timezone"] = args.timezone

    print(
        f"Zakres: {datetime.fromtimestamp(after):%Y-%m-%d %H:%M} - "
        f"{datetime.fromtimestamp(before):%Y-%m-%d %H:%M}"
        + (f", godziny {args.time_range} ({args.timezone})" if args.time_range else "")
    )

    try:
        response = client.get("/api/events", params=params, timeout=60)
        response.raise_for_status()
    except httpx.HTTPError as err:
        sys.exit(f"Nie udało się pobrać listy zdarzeń: {err}")

    events = response.json()

    if len(events) >= args.pool:
        print(
            f"Uwaga: trafiono w limit puli ({args.pool}), więc losowanie objęło tylko "
            "najnowsze zdarzenia z zakresu. Zwiększ --pool albo zawęź zakres."
        )

    return events


def time_bucket(start_time: float) -> str:
    """Dzieli dobę na cztery przedziały, żeby wymusić różnorodność oświetlenia."""
    hour = datetime.fromtimestamp(start_time).hour

    if 6 <= hour < 11:
        return "rano"
    if 11 <= hour < 17:
        return "dzien"
    if 17 <= hour < 22:
        return "wieczor"

    return "noc"


def load_existing(out_dir: Path, overwrite: bool) -> tuple[set[str], list[str], int]:
    """Wczytuje stan istniejącego zbioru: pobrane zdarzenia i kolejność klas."""
    meta_path = out_dir / "meta.jsonl"
    classes_path = out_dir / "classes.txt"

    if overwrite or not meta_path.exists():
        return set(), [], 0

    known_ids = set()
    count = 0

    for line in meta_path.read_text().splitlines():
        if line.strip():
            known_ids.add(json.loads(line)["event_id"])
            count += 1

    classes = classes_path.read_text().split() if classes_path.exists() else []
    print(f"Istniejący zbiór: {count} klatek, klasy {classes}")

    return known_ids, classes, count


def select_events(
    events: list[dict], args: argparse.Namespace, known_ids: set[str]
) -> list[dict]:
    """Wybiera zdarzenia rozkładając je równo po kamerach, etykietach i porach doby."""
    rng = random.Random(args.seed)
    by_camera: dict[str, dict[tuple[str, str], list[dict]]] = defaultdict(lambda: defaultdict(list))
    skipped = 0

    for event in events:
        if event["id"] in known_ids:
            skipped += 1
            continue

        if not event.get("data", {}).get("box"):
            continue

        key = (event["label"], time_bucket(event["start_time"]))
        by_camera[event["camera"]][key].append(event)

    if skipped:
        print(f"Pominięto {skipped} zdarzeń pobranych wcześniej")

    selected = []

    for camera, buckets in by_camera.items():
        available = sum(len(bucket) for bucket in buckets.values())

        for bucket in buckets.values():
            rng.shuffle(bucket)

        picked: list[dict] = []
        bucket_keys = sorted(buckets)
        # rundy po kubełkach: najpierw po jednym z każdego, potem kolejne
        while len(picked) < args.per_camera:
            added = False

            for key in bucket_keys:
                if len(picked) >= args.per_camera:
                    break

                while buckets[key]:
                    candidate = buckets[key].pop()
                    too_close = any(
                        abs(candidate["start_time"] - other["start_time"]) < args.min_gap
                        for other in picked
                    )

                    if not too_close:
                        picked.append(candidate)
                        added = True
                        break

            if not added:
                break

        print(f"{camera}: wybrano {len(picked)} z {available} dostępnych zdarzeń")
        selected.extend(picked)

    rng.shuffle(selected)
    return selected


def to_yolo_line(class_id: int, box: list[float]) -> str:
    """Frigate zapisuje box jako (x, y, w, h) względne, YOLO chce (xc, yc, w, h)."""
    x, y, w, h = box
    return f"{class_id} {x + w / 2:.6f} {y + h / 2:.6f} {w:.6f} {h:.6f}"


def main() -> None:
    args = parse_args()
    client = httpx.Client(base_url=args.url.rstrip("/"), headers=build_headers(args.header))

    known_ids, classes, existing_count = load_existing(args.out, args.overwrite)

    events = fetch_events(client, args)
    print(f"Pobrano {len(events)} zdarzeń z zakresu")

    if args.submitted:
        selected = [
            event
            for event in events
            if event["id"] not in known_ids and event.get("data", {}).get("box")
        ]
        false_positives = sum(1 for event in selected if event.get("false_positive"))
        print(f"Nowe ocenione zdarzenia: {len(selected)}, w tym fałszywe: {false_positives}")
    else:
        selected = select_events(events, args, known_ids)

    if not selected:
        sys.exit("Brak nowych zdarzeń spełniających kryteria")

    # nowe klasy dopisywane są na koniec, żeby nie przesunąć indeksów w już
    # poprawionych etykietach
    for label in sorted({event["label"] for event in selected if not event.get("false_positive")}):
        if label not in classes:
            classes.append(label)

    class_ids = {label: index for index, label in enumerate(classes)}

    if args.dry_run:
        print(f"\n[dry-run] Pobrano by {len(selected)} klatek, klasy: {', '.join(classes)}")
        return

    split_index = int(len(selected) * (1 - args.val_split))

    for split in ("train", "val"):
        (args.out / "images" / split).mkdir(parents=True, exist_ok=True)
        (args.out / "labels" / split).mkdir(parents=True, exist_ok=True)

    meta_mode = "w" if (args.overwrite or existing_count == 0) else "a"
    saved = 0

    with (args.out / "meta.jsonl").open(meta_mode) as meta_file:
        for index, event in enumerate(selected):
            split = "train" if index < split_index else "val"
            timestamp = datetime.fromtimestamp(event["start_time"]).strftime("%Y%m%d-%H%M%S")
            stem = f"{event['camera']}_{event['label']}_{timestamp}_{event['id'].split('.')[-1]}"

            try:
                response = client.get(
                    f"/api/events/{event['id']}/snapshot.jpg",
                    params={"bbox": 0, "timestamp": 0, "crop": 0, "quality": 95},
                    timeout=30,
                )
                response.raise_for_status()
            except httpx.HTTPError as err:
                print(f"Pominięto {event['id']}: {err}")
                continue

            (args.out / "images" / split / f"{stem}.jpg").write_bytes(response.content)
            # a false positive must not be labeled; the frame becomes a negative example
            label_text = (
                ""
                if event.get("false_positive")
                else to_yolo_line(class_ids[event["label"]], event["data"]["box"]) + "\n"
            )
            (args.out / "labels" / split / f"{stem}.txt").write_text(label_text)

            meta_file.write(
                json.dumps(
                    {
                        "file": f"images/{split}/{stem}.jpg",
                        "event_id": event["id"],
                        "camera": event["camera"],
                        "label": event["label"],
                        "score": event["data"].get("score"),
                        "top_score": event["data"].get("top_score"),
                        "start_time": event["start_time"],
                        "bucket": time_bucket(event["start_time"]),
                        "zones": event.get("zones", []),
                        "box": event["data"]["box"],
                        "region": event["data"].get("region"),
                        "false_positive": bool(event.get("false_positive")),
                        "prelabeled": False,
                    }
                )
                + "\n"
            )
            saved += 1

            if saved % 25 == 0:
                print(f"Zapisano {saved}/{len(selected)}...")

    (args.out / "classes.txt").write_text("\n".join(classes) + "\n")
    (args.out / "dataset.yaml").write_text(
        # no 'path' key: ultralytics then resolves splits relative to this file
        # instead of the current working directory
        "train: images/train\n"
        "val: images/val\n"
        "names:\n" + "".join(f"  {index}: {name}\n" for index, name in enumerate(classes))
    )

    print(f"\nDodano {saved} klatek, zbiór liczy teraz {existing_count + saved}")
    print(f"Klasy: {', '.join(classes)}")
    print("Nowe etykiety zawierają TYLKO jeden obiekt na klatkę (tak zapisuje je Frigate).")
    print("Uruchom prelabel.py, a potem popraw wynik w labelImg.")


if __name__ == "__main__":
    main()
