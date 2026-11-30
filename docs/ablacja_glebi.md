# Czy głębia pomaga? Ablacja RGB / RGB-D / głębia z RGB

**Pytania:**

1. Czy mapa głębi z sensora poprawia szacowanie kalorii i makroskładników względem samego zdjęcia RGB?
2. Czy da się wygenerować głębię z samego RGB, a jeśli tak, czy zastąpi ona sensor?

**Odpowiedź w skrócie:** głębia z sensora daje niewiele, średnio −0,23 pp błędu. Zysk widać tylko przy kaloriach
i masie (ok. −1 pp). Głębię da się przewidzieć z RGB dość dokładnie (ok. 0,55 cm błędu na piksel), ale jako
dodatkowe wejście ta głębia **pogarsza** wynik (+0,7 pp względem samego RGB). Model głębi widzi tylko to samo
zdjęcie, więc nie wnosi nowej informacji, tylko szum.

## Ustawienia

Wszystkie trzy warianty mają tę samą architekturę i hiperparametry (`sota/train.py`): DINOv3 ViT-B/16
douczany w całości, wejście 336x448, 40 epok, batch 16 (`--accum 2`), `--head-hidden 512`, seed 0.

| | dań | uwagi |
|---|---|---|
| trening | 2722 | `depth_train_ids` + 228 dań z Cafe 2 spoza oficjalnych splitów, bez 1 odstającej etykiety |
| walidacja | 259 | wydzielona z `depth_train_ids` |
| test | 507 | oficjalny `depth_test_ids` |

| wariant | polecenie |
|---|---|
| tylko RGB | `python sota/train.py --name abl_rgb --no-depth --head-hidden 512` |
| RGB + prawdziwa głębia | `python sota/train.py --name abl_depth_real --head-hidden 512` |
| RGB + głębia z RGB | `python sota/depth_from_rgb.py --folds 3 --epochs 10`, potem `python sota/train.py --name abl_depth_pred --depth-source pred --head-hidden 512` |

Model głębi (`sota/depth_from_rgb.py`) to ten sam ViT-B z lekkim dekoderem konwolucyjnym na cechach z 4 głębokości
sieci, trenowany stratą L1 na mapie wysokości nad stołem (cm). Dania treningowe dostają predykcje
**out-of-fold**: każde danie przewiduje model, który go nie widział (3 foldy). Inaczej model kalorii uczyłby się
na nierealnie dobrej głębi. Walidację i test przewiduje model wytrenowany na całym zbiorze treningowym.

Każdy trening szedł z ogranicznikiem GPU ([gpu.md](gpu.md)): ok. 66 min na wariant plus ok. 1 h na model głębi.

## 1. Wpływ głębi na szacowanie kalorii i makro

![Błąd na teście](img/ablacja_glebi/test_mae.png)

Test, 507 dań, % MAE (MAE / średnia na teście, jak w pracy Nutrition5k), z TTA:

| wariant | kcal | masa | tłuszcz | węgl. | białko | **średnio (5)** | śr. makro (3) | walidacja (5) |
|---|---|---|---|---|---|---|---|---|
| tylko RGB | 16,0 | 10,9 | 23,6 | **20,5** | **22,7** | 18,76 | **22,29** | **13,84** |
| RGB + prawdziwa głębia | **15,1** | **10,0** | **23,0** | 21,4 | 23,2 | **18,53** | 22,53 | 13,99 |
| RGB + głębia z RGB | 16,4 | 11,3 | 24,3 | 21,6 | 23,7 | 19,47 | 23,21 | 14,01 |

- **Kalorie i masa:** prawdziwa głębia daje ok. 1 pp. To jedyny wyraźny zysk i ma fizyczny sens, bo głębia mówi,
  *ile* jedzenia leży na talerzu.
- **Makroskładniki:** brak zysku, a przy węglowodanach i białku jest nawet odrobinę gorzej. To, *z czego* danie
  się składa, widać na zdjęciu, nie w wysokości.
- **Średnio** różnica RGB vs RGB-D (0,23 pp) mieści się w rozrzucie między seedami. Na walidacji kolejność jest
  nawet odwrotna (13,84 vs 13,99).

![Przebieg walidacji](img/ablacja_glebi/val_curves.png)

Krzywe walidacyjne prawie się pokrywają. Trening na głębi z RGB przez cały czas jest minimalnie z tyłu.

## 2. Głębia przewidziana z samego RGB

| split | MAE wszystkich pikseli | MAE pikseli jedzenia (> 1 cm) | korelacja objętości dania | śr. błąd względny objętości |
|---|---|---|---|---|
| trening (out-of-fold) | 0,55 cm | 0,57 cm | 0,69* | 7,0% |
| walidacja | 0,48 cm | 0,48 cm | 0,94 | 7,7% |
| test | 0,55 cm | 0,55 cm | 0,92 | 13,2% |

\* zaniżone przez 4 dania z wadliwą głębią z sensora, patrz wykres niżej. Bez 5 najgorszych dań: 0,97.

![Przykłady głębi](img/ablacja_glebi/depth_examples.png)

Przewidziana mapa jest gładka i nie ma dziur, które ma sensor (białe plamy na krawędziach i błyszczących
fragmentach). Kształt i wysokość dania model łapie dobrze. Błąd koncentruje się na krawędziach naczyń
i na wysokich, nierównych daniach.

![Objętość: RGB vs sensor](img/ablacja_glebi/volume_scatter.png)

Objętość dania (suma wysokości po pikselach) z głębi przewidzianej z RGB zgadza się z objętością z sensora:
r = 0,92 na teście. W zbiorze treningowym są 4 dania, dla których sensor podaje ok. 10 razy większą objętość
niż jakiekolwiek inne danie. To niemal na pewno błędy pomiaru, a model z RGB szacuje je sensownie. Na teście
widać też grupę dań, w których sensor widzi wyraźnie mniej jedzenia niż model.

## Wnioski

1. **Głębia z sensora prawie nie pomaga** w tej architekturze: kilka procent względnie przy kaloriach i masie,
   zero przy makro. Mocny backbone RGB (DINOv3) sam wyciąga większość informacji o porcji ze zdjęcia z góry
   i ze stałej wysokości kamery.
2. **Głębię da się syntetycznie wygenerować z RGB** (ok. 0,5 cm błędu, korelacja objętości 0,92), ale jako
   wejście **nie zastępuje sensora** i pogarsza wynik. Nie niesie informacji spoza zdjęcia, a jej błędy są
   szumem. Wciąż może się przydać do zdjęć bez sensora, np. do zbiorów spoza Nutrition5k.
3. Dla jakości modelu ważniejsze są **dane i pretrening** (więcej dań, Food2K, NutritionVerse) niż sensor głębi.
4. Warto wyczyścić dania z wadliwą głębią z sensora (4 w treningu). Mogą szkodzić wariantowi RGB-D.

**Ograniczenie:** każdy wariant trenowany raz (seed 0). Różnice < 1 pp mogą być losowe. Do potwierdzenia
trzeba powtórzyć je na 2–3 seedach (ok. 6,5 h przy limitach GPU).

## Odtworzenie

```bash
python sota/build_cache.py
python sota/train.py --name abl_rgb --no-depth --head-hidden 512
python sota/train.py --name abl_depth_real --head-hidden 512
python sota/depth_from_rgb.py --folds 3 --epochs 10      # -> data/nutrition5k/cache/height_pred_384x512.npy
python sota/train.py --name abl_depth_pred --depth-source pred --head-hidden 512
python scripts/plot_depth_ablation.py                     # wykresy -> docs/img/ablacja_glebi/
```
