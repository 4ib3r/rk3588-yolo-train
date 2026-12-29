# Douczanie YOLO26 dla Frigate na RK3588

Narzędzia do zbudowania własnego zbioru treningowego z klatek Frigate, delikatnego
douczenia modelu YOLO26 i skompilowania go do `.rknn` z kwantyzacją hybrydową dla
NPU w RK3588 (Orange Pi 5, Rock 5B i podobne).

Cały proces i wyniki opisuje artykuł
[Własny model YOLO26 dla Frigate na NPU Orange Pi 5](https://iot.slawi.eu/pl/posts/yolo26-frigate-orange-pi-5/)
([English version](https://iot.slawi.eu/posts/yolo26-frigate-orange-pi-5/)).

## Wymagania

- [uv](https://docs.astral.sh/uv/). Każdy skrypt ma zależności w nagłówku
  (PEP 723), więc `uv run skrypt.py` sam zbuduje środowisko.
- Frigate **0.18.0 lub nowszy** z detektorem `rknn`. Wcześniejsze wersje mają
  błąd formatu ramek w NMS (#23876), który wycina poprawne detekcje.
- Stacja robocza x86_64 z Linuksem: `rknn-toolkit2` działa tylko tam.
- GPU do treningu: Colab (notebook) albo lokalna karta. Katalog `train/` jest
  przygotowany pod AMD Radeon 890M (`gfx1150`, ROCm), ale da się go przestawić
  na inną kartę (patrz `train/README.md`).

## Pliki

| Plik | Rola |
| --- | --- |
| `grab_frames.py` | pobiera klatki zdarzeń z Frigate i buduje szkielet zbioru YOLO |
| `prelabel.py` | dooznacza wszystkie obiekty w kadrze dużym modelem (yolo11x) |
| `make_regions.py` | wycina regiony 320x320 tak, jak widzi je detektor Frigate |
| `make_calib.py` | zestaw kalibracyjny do kwantyzacji INT8 |
| `export_onnx.py` | eksport do ONNX z jednym surowym wyjściem `(1, 4+nc, N)` |
| `hybrid.py` | kompilacja do `.rknn`: backbone INT8, głowica float16 |
| `sim_compare.py` | porównanie modeli fp32 i po kwantyzacji (symulator RKNN) z dekodowaniem Frigate |
| `finetune_yolo26.ipynb` | trening w Google Colab |
| `train/` | trening na lokalnym GPU: środowisko, `train.py`, `compare.py` |

## Szybki start

```bash
export FRIGATE_URL=http://frigate.local:5000

# 1. Zbiór: losowe klatki zrównoważone po kamerach i porach doby
uv run grab_frames.py --per-camera 60 --days 60 --pool 8000

# 2. Wstępne etykiety wszystkich obiektów (Intel iGPU: --device intel:gpu)
uv run prelabel.py --dataset dataset --imgsz 1280

# 3. Ręczna poprawa w labelImg (Python 3.9, nowsze psują PyQt5)
cp dataset/classes.txt dataset/labels/train/ && cp dataset/classes.txt dataset/labels/val/
uvx --python 3.9 --from labelImg labelImg dataset/images/train dataset/classes.txt dataset/labels/train

# 4. Regiony w skali, w jakiej widzi je Frigate
uv run make_regions.py --dataset dataset

# 5. Trening: Colab (finetune_yolo26.ipynb) albo lokalnie (train/)
# 6. Kompilacja dla NPU
uv run export_onnx.py yolo26l_ft --imgsz 320
uv run make_calib.py --count 150
uv run hybrid.py yolo26l_ft --out yolo26l_ft_320_hybrid_rk3588.rknn
```

## Zbieranie błędnych detekcji przez Frigate+

Najcenniejsze klatki to te, na których model się pomylił. W Eksploracji Frigate,
w szczegółach zdarzenia, sekcja **Wyślij do Frigate+** pyta, czy obiekt jest
poprawnie rozpoznany. Odpowiedź "nie" zapisuje zdarzenie jako fałszywą detekcję.

```bash
uv run grab_frames.py --submitted --days 10       # nowe ocenione zdarzenia
uv run prelabel.py --dataset dataset --only-new   # tylko nowe klatki
uv run make_regions.py --dataset dataset
```

- Fałszywa detekcja nie trafia do etykiet, a `make_regions.py` wycina dokładnie
  region, na którym detektor się pomylił.
- `prelabel.py --only-new` oznacza pozostałe obiekty w kadrze i pomija ramkę
  pokrywającą się ze zgłoszoną fałszywą detekcją. **Przejrzyj wynik**: na kadrze
  z fałszywą osobą bywa też prawdziwa.
- Zgłoszenie wysyła obraz do chmury Frigate+ i wymaga klucza `PLUS_API_KEY`.
- Snapshoty są domyślnie trzymane 10 dni, więc pobieraj zgłoszenia co tydzień.
- Prawdziwa osoba w niechcianym miejscu to nie jest fałszywa detekcja. Na to są
  maski i strefy.

## Ocena przed wdrożeniem

```bash
# na maszynie z GPU: mAP i fałszywe osoby, w pełnej precyzji
cd train && uv run compare.py --base yolo26l.pt --new out/yolo26l_ft.pt --show-false out/false.jpg

# na stacji roboczej: to samo po kwantyzacji hybrydowej, w symulatorze RKNN
uv run export_onnx.py yolo26l --imgsz 320
uv run sim_compare.py yolo26l yolo26l_ft --dataset dataset --calib calib.txt
```

`sim_compare.py` używa portu dekodowania `yolo-generic` z Frigate (próg 0,4, NMS bez
rozróżniania klas z IoU 0,4, maksymalnie 20 detekcji), więc różnica między kolumną
`fp32` i `rknn` to wyłącznie efekt kwantyzacji.

Zestaw kalibracyjny zmienia wyniki modelu po kwantyzacji (u mnie do 0,04 AP50 przy
tym samym modelu, czyli w granicach szumu małego zbioru walidacyjnego). Warto
porównać kilka wariantów i zapisać wybrany razem z obrazami kalibracyjnymi:

```bash
uv run make_calib.py --count 150 --list calib_a.txt --out calib_a
uv run make_calib.py --count 300 --regions --list calib_b.txt --out calib_b   # wycinki 320x320
uv run sim_compare.py yolo26l_ft --dataset dataset --calib calib_a.txt --export yolo26l_ft --export-dir out_a
uv run sim_compare.py yolo26l_ft --dataset dataset --calib calib_b.txt --export yolo26l_ft --export-dir out_b
```

`--export` zapisuje dokładnie przetestowany model: symulator RKNN nie uruchamia
gotowego pliku `.rknn`, a budowanie z tą samą kalibracją jest powtarzalne.

## Konfiguracja Frigate

```yaml
detectors:
  rknn:
    type: rknn
    num_cores: 0

model:
  path: /config/model_cache/yolo26l_ft_320_hybrid_rk3588.rknn
  model_type: yolo-generic
  width: 320
  height: 320
  input_tensor: nhwc
  input_pixel_format: rgb
  input_dtype: int
  labelmap:          # kolejność z dataset/classes.txt
    0: car
    1: person
    2: dog
```

Model bez douczenia (80 klas COCO) używa `labelmap_path: /labelmap/coco-80.txt`.

## Najczęstsze problemy

| Objaw | Przyczyna | Rozwiązanie |
| --- | --- | --- |
| proces ubity przez OOM przy `prelabel.py` | lista ścieżek jako `source` to jeden batch całego zbioru | skrypt podaje porcje `--batch` |
| labelImg: `TypeError: setValue(... 'float')` | PyQt5 na Pythonie 3.10+ | `uvx --python 3.9` |
| labelImg nie pokazuje ramek | brak `classes.txt` obok etykiet | skopiuj go do `labels/train` i `labels/val` |
| `Dataset images not found` w Colabie | `path: .` jest liczone od katalogu roboczego | `dataset.yaml` bez klucza `path` |
| score 1.44 po kwantyzacji | wspólna skala INT8 dla ramek i score'ów | `hybrid.py` zamiast zwykłego INT8 |
| `unusable output shape (1, 300, 6)` | YOLO26 ma głowicę end-to-end | `export_onnx.py` wyłącza `end2end` |

## Licencja

[AGPL-3.0](LICENSE), tak jak `ultralytics`, z którego korzystają skrypty.
