# Holding out illuminations after excluding ring 3

## Inputs and exclusion

The source is the [July 28 USAF target](https://huggingface.co/datasets/rspcunningham/imaged-data/tree/0621cefa83db81b4cca588f1a2050c17e14d9926/20260728-122052-usaf-g9) and the [ImAGeD solver](https://github.com/rspcunningham/imaged/tree/683f0ef2e269ab252b74e49aa83eedc7a52e2dfd). The experiment uses the same 224 × 224 green sensor crop as the earlier experiment, rows 248–471 and columns 400–623 inclusive. The complex object is 896 × 896.

The acquisition owner flagged ring 3 after the original evaluation. We excluded all 16 illuminated frames labelled `imG-03-*` and the corresponding `darkG-03.npy`. That dark reference was recorded immediately before the ring, at the same 12 ms exposure as the center and rings 1 and 2. Including it in the average could carry a problem in the flagged block into the other views. The rerun removes it before dark subtraction, leaving three 12 ms dark frames and one at each longer exposure. The original raw dataset and earlier fits are unchanged.

The [split file](splits.json) keeps the original assignment of every retained view. In each noncentral ring, the last numeric index modulo four specifies the test fold. The center always belongs to training.

| Physical ring | Total | Training per fold | Held out per fold |
|---|---:|---:|---:|
| Center | 1 | 1 | 0 |
| 1 | 8 | 6 | 2 |
| 2 | 12 | 9 | 3 |
| 4 | 24 | 18 | 6 |
| 5 | 36 | 27 | 9 |
| 6 | 48 | 36 | 12 |
| **Total** | **129** | **97** | **32** |

The [coverage calculation](coverage.csv) uses the measured LED positions and nominal circular aperture on a 3,201 × 3,201 grid. Each training set covers 99.55% of the union of the 129 retained illuminations. This measures geometry alone. Noise, redundancy and conditioning affect what can be recovered.

## Training

The solver demosaics the green channel, subtracts mean dark images by exposure, and divides by exposure duration. The maximum corrected training intensity normalizes both training and test images within each fold. The absolute scale can change between folds. Dark frames are shared between training and test, so both may contain correlated calibration noise.

All fits start from the central capture. The same object, pupil and per-LED gains are optimized for 200 full-batch AdamW steps with zero weight decay, phase order 3 and amplitude order 0. Learning rates are 0.1 for the object, gains and learned backgrounds and 0.01 for the pupil. The amplitude loss includes an intensity floor of 0.01. The reported training loss is the last logged value, just before the final update. Test predictions use the final updated parameters.

| Code | Background during reconstruction |
|---|---|
| `zero` | Zero for every LED |
| `ring` | Six nonnegative offsets, one per physical radius including the center |
| `learned` | One nonnegative offset for each of the 97 training LEDs |

The shared model maps physical labels 0, 1, 2, 4, 5 and 6 to six parameters without an unused group. Each starts at the mean of the default per-LED initial offsets within its group. All twelve reconstructions use the cleaned data, with no warm start from the previous run.

## Prediction

Freeze the object and pupil and compute intensity *p* at each of the 32 unseen positions with unit gain and zero background. For observed signed intensity *y*, the pixel loss is

```text
(sqrt(g p + b + 0.01) − sqrt(max(y + 0.01, 0)))²
```

The primary comparison learns two nonnegative values per new view, gain *g* and background *b*, from calibration pixels. The same budget applies even to the model trained with zero background. Each image is tiled into 8 × 8 squares of 28 × 28 pixels. Trimming three pixels per side leaves six unused pixels between tiles. One tile parity class supplies 7,744 calibration pixels, the remaining three supply 23,232 query pixels. Rotate through the four parity classes and fit a new calibration each time. No query pixel enters its own calibration. The four mean query losses give one score per LED. Average the 128 distinct held-out LEDs with equal weight.

Four checks address different questions.

- **Relative error** divides the error of each LED by that of a flat predictor fitted on the same support pixels before averaging. This increases the influence of dim views.
- **Gain only** learns a nonnegative gain with the held-out offset fixed at zero.
- **Training only** takes the median gain and offset of training LEDs on the same ring. No measurement from a new view is used to calibrate it. The score uses all 30,976 non-guard pixels once.
- **Influence** recalculates the pooled per-LED versus shared comparison after omitting each view from the score in turn. All views remain in the main score.

The [original scores restricted to retained views](comparison/original_filtered.csv) are a diagnostic. Their reconstructions still used ring 3 and the previous dark average. [Matched rows](comparison/matched.csv) pair the same LED, fold and model between that diagnostic and the complete refit. Reporting changes across these procedures cannot separate the training exclusion from the small change in dark subtraction and normalization.

## Secondary tests

[Local tests](local/README.md) repeat the feature edits on the new fits. Their calibration masks differ from those of the primary experiment. The acquisition replay uses one additional measurement per remaining noncentral ring. It uses five views, down from six in the earlier study.

## Running the analysis

The compact archive contains code, splits, parameters, calibration records, tables, plots and simulation discrepancies. The full archive also includes the fitted objects, raw predictions and normalized test crops. Neither includes the 152 original sensor files. Keep the subdirectories in the same relative locations.

The fitted models used Linux CPU, Python 3.13.5, torch 2.9.1+cpu, NumPy 2.5.5, jaxtyping 0.3.11 and tqdm 4.70.1. Scoring, analysis and figures used Python 3.12.14, NumPy 2.3.5, SciPy 1.17.0, pandas 2.2.3 and Matplotlib 3.10.8. Other numerical libraries and thread settings may shift results. The commands below assume the current directory is this experiment, `python` has the analysis packages installed and `FIT_PYTHON` points to a Python environment with the fitting dependencies. Set the checkout and raw data paths accordingly.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python check.py
python plot.py
python coverage.py
```

These commands work on either archive. With the full archive, rebuild the scores and analyses without downloading the raw data.

```sh
python score.py --refresh
python compare.py
python sensitivity.py
python check.py
python plot.py
```

For a new fit use a separate copy of this directory, moving its previous `results` folder aside first. The solver resumes from the completion files under `results`. Use the original, complete raw data folder with its original manifest. The fitting script filters the data automatically after the source dataset validation.

```sh
export FIT_PYTHON=/path/to/torch/environment/bin/python
export PYTHONPATH=/path/to/imaged/src
study=/path/to/20260728-122052-usaf-g9
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 "$FIT_PYTHON" fit.py "$study"
"$FIT_PYTHON" verify.py "$study"
python score.py --refresh
python compare.py
python sensitivity.py
python check.py
python plot.py
```

The verifier checks every training fold against the repository preprocessor and every withheld prediction against the full-grid simulator in double precision. With arrays present, the checker also recomputes every query loss from saved predictions, observations and calibration coefficients. The scores test measurement prediction. There is no independent high-resolution reference for object fidelity. The four partially overlapping splits all come from one target and cannot support claims about new scenes.
