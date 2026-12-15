# Reproduction and checks

These scripts use the [earlier study](../imaged-stopping/METHODS.md), its tables, the matching `imaged-stopping-models.zip`, and optionally [the regularization study](../imaged-halos/README.md) for the comparison with independently refitted objects. Use the pinned checkout and the two Python environments described there. Keep the report directories side by side. Original measurement files do not need to be downloaded again. The model archive contains the preprocessed inputs, retained k-vectors, calibration and fitted states. The original gain trajectory in the comparison is the prior unmodified run.

From this directory, select an empty working directory. Intermediate dose predictions use about 2 GB. The gain experiment reproduces the training inputs and initialization using the archived data. A four-thread CPU replay agreed with the archived step 200 complex object to relative L2 error 1.01 × 10⁻⁷ or less. The model states are identical at the two splits in this replay. Only the gradients of the outer training log gains are zeroed while frozen. Their saved values are restored after each optimizer step. Their Adam moments decay during the freeze. All other trainable parameters and their optimizer moments continue normally. On release the gain moments resume from the decayed values. The archived replay arrays in snapshots contain inferred parameters at the two splits and at the final comparison. The free endpoint and all originals are in the prior model archive.

```sh
export PYTHONPATH=/path/to/imaged/src
export FIT_PYTHON=/path/to/torch/environment/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
work=/path/to/new/working-folder
mkdir -p "$work" tables
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 "$FIT_PYTHON" fork.py --out "$work"
"$FIT_PYTHON" probe.py --cache "$work"
python probe.py --cache "$work" --score
python directional.py --cache "$work"
python analyze.py
python analyze.py --results "$work"
python figures.py
```

For the optional direct comparison to the previous refits, specify the work directories produced by the prior study. This recomputes edge scores on untouched LEDs for the order of operations comparison in the report.

```sh
python compare.py --gains "$work" --work /path/to/halos/work --bright /path/to/halos/bright --early /path/to/halos/early
```

## Metrics

The original fits use a separate gain and offset per training light. See the original scoring report for amplitude loss and normalization. The original and intervention branches use the earlier matched masks for global prediction and the earlier regional masks for the six group 9 and twelve group 8 bar boxes. Local edge probes use their own disjoint calibration and query masks. Their absolute scores should not be compared directly with global scores.

The three previously used horizontal spans in the reconstructed object start at x = 484, 605 and 243 and end before x = 544, 669 and 290. Nominal edge rows are 225, 593 and 588. Divide intensity by the white-reference mean in rows 648–831 and columns 416–595. Average along each span. The mean of the three maximum intensities at offsets 0–13 minus one defines peak overshoot. One minus the mean of the following minima at offsets 12–24 defines the trough depth.

For local probes at steps 200, 500 and 1,000, edit all three strips together. Multiply the amplitude excess above the white RMS field by the requested removal fraction and subtract it. Extend it with cosine-squared ramps over 10 pixels at either horizontal end and four vertically. Retain phase and the unit amplitude bound. A negative dose is a boost, clipped by that bound. Keep the fitted pupil, every other object coordinate and the training calibration fixed. Use the exact ImAGeD forward implementation to compute all 129 predictions. Check the unedited training objective against the saved result. For the 32 withheld views, refit nonnegative gain and background per edit on the same 8,682 pixels outside all three sensor rectangles with a 12-pixel guard and spacing of two. Score one MSE per rectangle and weight the three equally. Each rectangle is 15 sensor pixels high, with the width of the corresponding span rounded outwards to whole sensor pixels plus three on each side. Compute percentage changes after averaging losses. The training scores use their training normalization, test scores use the fixed center scale. Each change compares like units.

The diagnostic field taper is one at radii up to 83 cycles per crop and falls to zero with a squared cosine over the next five cycles. The nominal union reaches approximately 82.4 cycles per crop. This radial filter is a diagnostic, not an exact projector for the finite sampled forward model. The smaller optional cutoff of 44 corresponds approximately to the inner rings. The field is filtered before intensity formation.
