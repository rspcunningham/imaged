# Training and held-out loss by illumination ring

The figure uses only the four per-LED background reconstructions from the [ring 3 exclusion experiment](../imaged-no-ring3/README.md). That run removed all 16 ring 3 illuminated images and their associated dark reference before preprocessing. Every fit used 97 training images on the same July target crop. The physical ring and zero-based LED numbers match the source filenames.

[PNG](loss-by-ring.png) · [Vector SVG](loss-by-ring.svg) · [Per image](by_led.csv) · [Per ring](by_ring.csv) · [Scoring sensitivity](sensitivity.csv)

**Training.** For each of the 388 image appearances across four fits, recompute the forward prediction with the final saved complex object, pupil, gain and offset. The training loss is the mean squared amplitude residual over the entire 224 × 224 image. The objective uses the same 0.01 intensity floor as the solver. Each point is the arithmetic mean of the three scores for that image when it was in training. The center used for initialization is present in all four training sets and has no test score. The [fold checks](validation.csv) compare the post-update losses with the solver's last logged values, recorded just before update 200. All four means agree within 0.04%.

**Held out.** Each of the 128 noncentral images was withheld once. Freeze the learned object and pupil. For each of four mask rotations, fit a nonnegative gain and offset on 7,744 support pixels and score 23,232 disjoint query pixels. Average the four losses per image. This is the original calibrated held-out measure for the per-LED model. All 128 values were independently rescored from the saved predictions.

**Ring summaries.** The table uses arithmetic means over LED images. The gap is 100 × (held-out ring mean / training ring mean − 1). The figure shows amplitude MSE multiplied by 1,000. CSVs use unscaled MSE. The zero of each vertical axis is fixed, with the upper limit varying by ring. The standard intensity divisor is computed on each fold's training images. Differences between the series include differences in how they are scored. All folds are from the same target.

**Sensitivity.** The optional check leaves the reconstructions untouched. It rescores training images using the same support and query masks and gain and offset fitting rule as the held-out images. In `sensitivity.csv`, `query_mse` preserves each training fit's original normalization. `common_mse` also puts each training image on the intensity scale used when that same image was held out. Neither replaces the actual training objective shown in the figure. With both controls, the held-out mean remains higher on all five rings.

## Reproduction

Run `python plot.py` with Matplotlib, NumPy and pandas to recreate the figure from the included CSVs. To regenerate the values, put the extracted files in a directory alongside the full `imaged-no-ring3` experimental folder, or specify the folder with `--experiment`. Follow its [dependencies and data instructions](../imaged-no-ring3/METHODS.md). The first command requires the ImAGeD Python environment. The two analyses also use pandas and SciPy.

```sh
"$FIT_PYTHON" extract.py "$study" --cache ./cache
python aggregate.py
python matched.py --cache ./cache
python plot.py
```
