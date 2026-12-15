# Local feature tests without ring 3

These exploratory tests reuse the twelve new fits and the [same 128 withheld views](../splits.json). The calibration mask and error region differ from the main test. Known bar locations and frequencies come from the [ImAGeD template](https://github.com/rspcunningham/imaged/blob/683f0ef2e269ab252b74e49aa83eedc7a52e2dfd/figures/mtf_template.json), distributed under its [license](inputs/LICENSE). The [filtered manifest](inputs/info.json) is included for geometry only.

## Local interventions

For 18 regions on the chart, fit the expected sinusoid to the complex object using weighted least squares with an intercept and a Hann taper. Subtract its centered, tapered component at full or half strength, or add half its strength. Clip the resulting complex field to unit amplitude. Repeat using the perpendicular wavevector and on a white patch. Separately copy the full-strength difference into a size-matched white rectangle with either sign. Each change starts from the original fit. The white rectangles overlap. The component generally has less energy in the control conditions and for the finest bars.

For each unseen view, fit a nonnegative gain and offset to the unedited prediction on 20,997 pixels outside all tested regions and their 12-pixel guard, also excluding the image border. Hold these values, the pupil and the rest of the object fixed. Forward-simulate each local modification and compare the new and original errors in the corresponding query rectangle. The unedited fit has the benefit of its own calibration. Neither alternative is reoptimized.

[Effects](effects.csv) are 100 times the difference of mean post-edit and pre-edit amplitude losses divided by the pre-edit mean. Each region and LED pair has equal weight. Positive means the change made the prediction worse. The count of affected regions averages over the 128 held-out views first. [Scale](effects_by_scale.csv), [region](effects_by_box.csv), [ring](effects_by_ring.csv) and [fold](effects_by_fold.csv) breakdowns are included. These interventions test sensitivity to deliberately changed features. They do not measure how often a naturally occurring artifact can be identified.

## Choosing additional images

For the shared-offset model the [selection script](design.py) predicts how much each edit changes the corresponding image patch. It uses only the fitted object, pupil, training-ring median gains and offsets and the geometry of candidate LEDs. For each edit, select one of the withheld LEDs on each of five noncentral rings. This costs 138 ms in recorded exposure time, excluding overhead, after 97 training views. The full set of 32 held-out measurements takes 1.194 s.

The [replay](replay.csv) reports how often the original had lower mean loss than the edited version, averaged over 18 regions and four folds. The same object is used throughout. Independent questions can select different additional angles.

- `specific` picks the largest predicted change per ring for a given edit.
- `random` averages all 3,888 combinations of one LED per ring.
- `axis` takes the best alignment with the spatial frequency axis, averaging exactly across ties.
- `shared` averages predicted change over all regions of the same edit type before choosing.
- `orientation_only` averages the forecasts for the eight other regions with the same orientation.
- `all` uses all 32 candidate views at a higher cost.

## Reproduction

From this directory, regenerate summaries and plots in either archive.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python evidence.py
python replay.py
python figure.py
python check_local.py
```

With the full archive or a fresh fit, first move the previous `probes` and `planted` directories aside in a working copy, since the simulation skips completed results. Run the following before the commands above.

```sh
python design.py
python detail_test.py --manifest inputs/info.json --template inputs/mtf_template.json
python detail_test.py --manifest inputs/info.json --template inputs/mtf_template.json --planted
```
