# Zasady używania GPU

Komputer z kartą (RTX 3070 Ti, 8 GB) bywa używany zdalnie, więc **żadne obliczenia projektu nie zajmują karty
w pełni**. Pilnuje tego `nutrition5k/gpu.py` (przeniesiony z projektu Liga), włączany automatycznie przy
`import nutrition5k` — a importuje go każdy skrypt w `baseline/` i `sota/`.

| | limit | jak |
|---|---|---|
| pamięć | **≤ 6 GB na proces** | alokator torch ograniczony do 5,5 GB (+ ok. 0,5 GB kontekstu CUDA); więcej = błąd braku pamięci, a nie zapchana karta |
| obciążenie | średnio **~60%** czasu (zawsze < 80%) | po zebraniu ~1 s pracy przerwa proporcjonalna (krótsze przerwy są niewidoczne dla `nvidia-smi`) |
| temperatura / wentylator | tylko sygnał, **nie sterujemy kartą** | ≥ 78°C albo wentylator ≥ 65% → tryb chłodzenia (40%) do ≤ 72°C i ≤ 55%; ≥ 84°C albo ≥ 85% → pauza do 72°C |

Pomiar (2026-11-30, `sota/train.py --accum 2`, ViT-B 336x448): średnio 55% obciążenia, 5,4 GB na całej karcie
(z tego ~0,9 GB to pulpit), maks. 80°C (wtedy tryb chłodzenia).

## Jak pisać kod liczący na GPU

- Trening: nic nie trzeba — hak po kroku każdego optymalizatora torch (też Lightning) działa sam.
- Pętla bez optymalizatora (predykcja, ewaluacja): `gpu.tick()` po każdej paczce.
- Treningi ViT-B w `sota/` uruchamiać z `--accum 2` (batch 16 w dwóch połówkach), inaczej nie zmieszczą się w 5,5 GB.
- **Jedno zadanie GPU naraz** — limit jest na proces. Przed długim zadaniem sprawdzić `nvidia-smi`.
- Nie zmieniać ustawień karty (limit mocy, wentylatory) — tylko odczyt czujników.

Zmienne środowiskowe (podnosić tylko po uzgodnieniu): `BIO_GPU_DUTY=0.6`, `BIO_GPU_MEM_GB=5.5`.
