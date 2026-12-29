# Trening na lokalnym GPU

Delikatne douczanie YOLO26 bez Colaba. Środowisko jest przygotowane pod
zintegrowany Radeon 890M (Ryzen AI 9 HX 370, `gfx1150`): PyTorch pochodzi
z indeksu AMD `repo.amd.com/rocm/whl/gfx1150/` i ma biblioteki ROCm w pakietach
pip, więc nie wymaga systemowej instalacji ROCm (wystarczy sterownik `amdgpu`
i dostęp do `/dev/kfd` oraz `/dev/dri`).

| Plik | Rola |
| --- | --- |
| `pyproject.toml`, `uv.lock` | ultralytics i torch ROCm dla gfx1150 |
| `check_gpu.py` | widoczność GPU, alokacja z pamięci współdzielonej, wydajność |
| `train.py` | trening z ustawieniami delikatnego douczania |
| `compare.py` | porównanie dwóch modeli na val (`--show-false` zapisuje podgląd błędów) |

## Instalacja

```bash
uv sync
uv run check_gpu.py
```

Inne GPU: zmień w `pyproject.toml` adres indeksu i wersje pakietów. Dla innych
układów AMD indeks ma postać `https://repo.amd.com/rocm/whl/<gfx>/`, dla NVIDIA
wystarczy usunąć sekcje `[tool.uv.sources]` i `[[tool.uv.index]]` oraz pakiety
`rocm*` i `triton`.

uv stosuje `[tool.uv.sources]` tylko do zależności bezpośrednich, dlatego
`rocm`, `rocm-sdk-*` i `triton` są wpisane wprost, choć ciągnie je torch.

## Trening

Skopiuj zbiór (z regionami z `make_regions.py`) do `dataset/` i uruchom w tle:

```bash
setsid nohup bash -c "uv run train.py --name yolo26l_ft > train.log 2>&1" < /dev/null > /dev/null 2>&1 &
tail -f train.log
```

Najlepsze wagi trafiają do `out/<nazwa>.pt`, wykresy do `runs/<nazwa>/`.
Przerwany trening: `uv run train.py --name yolo26l_ft --resume`.

## Uwagi

- 890M ma mały wydzielony VRAM, resztę pamięci bierze z GTT (współdzielonej
  z RAM). Przy błędach pamięci zmniejsz `--batch`.
- Pierwsze uruchomienie kompiluje kernele MIOpen przez kilka minut. Wynik trafia
  do `~/.cache/miopen` i kolejne treningi startują od razu.
- Ostrzeżenia `xnack 'Off' was requested` i brak bazy `gfx1150_8.HIP.fdb.txt`
  są nieszkodliwe.
