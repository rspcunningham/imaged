# Separating bright edge artifacts from fine detail

[Comparison figure](refinement.png) · [All four fits](all-folds.png) · [Measurements](tables/summary.csv) · [Bar perturbations](tables/probe_change.csv)

**A longer fit learns useful structure and amplifies bright rims at the same time.** With 500 updates instead of 200, prediction error on the group 9 bar regions in withheld outer LEDs falls by 12.6%. Error pooled across the frame and LEDs falls by only 1.0%. The local outer-ring curve reaches its lowest sampled value at 575. Increasing to 1,000 raises group 9 contrast by another 25% relative to 500, but slightly worsens the local test. The data do not justify interpreting all of that additional contrast as resolution.

![Selected fields, average edge profiles and outer-LED local errors](refinement.png)

## A short intervention

I used the [original four splits](../imaged-stopping/METHODS.md) of the July chart, with all of ring 3 and its dark removed. The original fits learn one gain and one background per training LED. I froze those parameters and the pupil, then updated only the complex object for 48 steps on the 97 training images per fold. All three refinements start from the same 1,000-update fields. The control uses the same new solver and constraints without either penalty. It controls for the solver switch, extra optimization and frozen optics.

| Start and refinement | Peak above white | White variation | Fine-bar response | All withheld | Outer, fine bars | Outer, group 8 |
|---|---:|---:|---:|---:|---:|---:|
| 200 | 28.4% | 8.82% | 0.159 | 0.8281 | 0.4233 | 0.4904 |
| 500 | 48.9% | 10.25% | 0.330 | 0.8199 | 0.3700 | **0.4758** |
| 1,000 | 71.7% | 11.79% | 0.413 | 0.8205 | 0.3741 | 0.4824 |
| 1,000 + plain | 76.4% | 12.25% | 0.430 | 0.8202 | 0.3735 | 0.4798 |
| 1,000 + total variation | 54.9% | 7.25% | 0.345 | 0.8166 | **0.3674** | 0.4825 |
| 1,000 + total variation and soft limit | **10.8%** | **5.59%** | 0.261 | **0.8164** | 0.3778 | 0.5073 |

The final three columns report held-out amplitude MSE × 1,000. A smaller value is better. The global error is very close for the two regularized variants. Adding the brightness penalty worsens the group 8 error by 5.1% relative to the original 1,000 and 3.4% relative to 200. It also reduces fine-bar contrast relative to the late fit. This is a real trade-off. See [per-ring scores](tables/fine_by_ring.csv) for differences within the outer rings.

### What changed in the loss

For an object field *z*, I added isotropic total variation of the complex field and a one-sided penalty to the original mean amplitude MSE. A large penalty on all high frequencies could erase the bars. TV makes repeated oscillations expensive while allowing individual jumps. The second term discourages transmission brighter than a plausible clear region. Its threshold is estimated from the starting reconstruction alone, in the model's units.

```text
J = training MSE
  + 0.0015 mean(sqrt(|dx z|² + |dy z|² + 0.008²) − 0.008)
  + 0.035 mean(max(|z| − c, 0)²)

c = 1.05 median(|starting field|)
```

Differences are forward one-pixel differences over the common interior. The plain control sets both coefficients to zero. TV alone sets the second to zero. I used accelerated projected gradient updates on real and imaginary components together, step 0.45 on the objective multiplied by the number of object pixels, with projection onto the original unit disk. Intermediate losses in [the log](tables/optimization.csv) are at the extrapolated points. The last row per condition is the final iterate.

The soft limit is a **chart-specific assumption**. Most of this field is clear, so the median amplitude is a useful reference. A true blank-field calibration and a fixed gain convention would be preferable. For a general specimen, phase contrast, illumination variation and true bright structure can make this constraint wrong. Forcing down bright rims could also move error into phase or dark fringes. The trough just beyond the three sampled edges rises from 0.62 to 0.81 times white after the combined refit. Some oscillation clearly remains.

## Do the outer rings support the fine detail?

The six group 9 rectangles have nominal frequencies 512, 575 and 645 line pairs/mm, each in two orientations. At 525 nm the nominal object-field cutoff from the center plus the first two rings reaches about 468 line pairs/mm. Ring 4 extends it to about 674, ring 5 to 772 and ring 6 to 887. The calculation uses the largest illumination NA plus the nominal 0.15 objective NA, divided by wavelength. The rings have overlapping passbands. Each measured intensity also mixes object frequencies.

For each of 108 withheld outer LEDs we calibrated two scalars on the same 19,816 pixels outside the chart rectangles and a guard band. We then measured the mean squared amplitude error separately inside the six group 9 rectangles. We also intervened on the fitted object inside each rectangle. A Hann-weighted regression fits a constant and two quadratures at the intended bar frequency. Subtract the tapered, centered sinusoidal component locally, respecting the unit amplitude bound. Reproject through the frozen pupil and use the same calibration. Repeat on the perpendicular axis and with the original component increased by half. The [code](probe.py) implements these edits independently for each box and uses a direct Fourier propagation check.

For the 1,000-step combined refit, weakening the expected component **raises local held-out loss by 30.2%**. The perpendicular control changes it by +0.019%. The intended edit increases pooled error in all six boxes, although the weakest result is only +3.4%. Increasing the component also hurts on average. These results support the presence of relevant structure even after the bright peaks are suppressed. The perpendicular edits are often smaller, so their small effect alone cannot establish specificity. This test freezes the rest of the solution and the unedited calibration. It cannot verify exact contrast, phase, or unique recovery. Changes between methods depend on the size of the fitted components, so larger perturbation effects do not rank reconstruction quality.

## How the two goals were measured

- **Bright rims.** I chose three visible exterior edges after inspecting the chart. The horizontal spans and approximate edge rows on the 896 × 896 object grid are (484–543, 225), (605–668, 593), and (243–289, 588). Average intensities along each span after division by that iterate's white-reference mean. Find the peak in the first 14 rows outside the edge and subtract one. Average those peaks across edges and folds. The plotted line averages profiles first, so its peak can be lower. The saved [profiles](tables/edge_profiles.csv) allow inspection. As a broader check, the 95th percentile just outside dark features in a mask derived from the central LED fell from 1.67 to 1.11 times white.
- **Recovery.** Bar response measures modulation at a known chart frequency, normalized by the white mean. A high response can include ringing. The stronger checks here are prediction on the outer LEDs and the perturbation test. Neither has a ground-truth complex field. White variation is the standard deviation divided by the mean in the existing white patch. No chart regions were used for gradients.
- **The plateau.** On doubling from 100 to 200 to 400 to 800 updates, the training MSE × 1,000 is 0.5580, 0.5318, 0.5161 and 0.5065. The improvements shrink with each doubling. A straight line against log updates would have equal changes per doubling. I would describe diminishing returns without claiming a logarithmic law. The held-out fine-bar loss on outer rings reaches its minimum well before the optimizer stops.

This is an exploratory study on one previously inspected acquisition. The folds share training images, dark references and a target. The weights, solver, edge locations and evaluation probes were chosen during this analysis. The brightness penalty was added after seeing what TV alone left behind. The proposed criteria need to be fixed before a new acquisition. Direct image interpolation remains a useful control for measurement prediction and cannot itself produce an object field.

## Reproduction

Use this directory beside the previous `imaged-stopping` directory and `imaged-stopping-models.zip`. See the [original setup](../imaged-stopping/METHODS.md) for exact versions, source and environment names. No new download of the original sensor images is needed. The two scoring scripts import the earlier calibration and region definitions. The refinement only needs the archived fields, measured crops, retained wavevectors and the pinned [ImAGeD implementation](https://github.com/rspcunningham/imaged/tree/683f0ef2e269ab252b74e49aa83eedc7a52e2dfd). Run `python check.py` with NumPy and pandas for a quick consistency check on the delivered tables.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH=/path/to/imaged/src
export FIT_PYTHON=/path/to/fitting/environment/bin/python
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 "$FIT_PYTHON" refine.py --output work
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 "$FIT_PYTHON" refine.py --output bright --weights .0015 --bright .035
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 "$FIT_PYTHON" refine.py --output early --start 500 --weights .0015 --bright .035
python measure.py --work work --bright bright
python probe.py --work work --bright bright
python measure.py --work work --bright bright --early early --names early --out tables/earlier
python probe.py --work work --bright bright --early early --names early --out tables/earlier
python chart.py --work work --bright bright
python check.py
```

The archive includes `objects.npz` with full 896 × 896 complex fields named by fold and variant. For instance, `fold0_bright` is the combined refit from 1,000 and `fold0_early` starts at 500. The corresponding starting pupil, gains and backgrounds in the earlier archive are unchanged. Relative numerical discrepancies depend on thread counts and software. New predictions from the unmodified checkpoints agree with the previous scores within the enforced 0.01% relative tolerance. All bar perturbation profiles were checked against the forward model on their original unmodified rectangles.

## Follow-up at 500 updates

The same two penalties applied for 48 steps from the 500-update model reduce peak overshoot to 8.5%, white variation to 5.19% and pooled test loss to 0.8149. But the outer-ring group 9 score is 0.3902, worse than 0.3778 when starting from 1,000. Weakening the bars raises average prediction loss by 22.9%, yet one of the six regions benefits slightly from weakening. The [earlier-start results](tables/earlier/summary.csv) illustrate why selecting the smallest global score or the least ringing can sacrifice useful information.

For an experiment on a fresh chart I would use a measured blank reference, estimate a tolerance for its variation, and choose the weakest penalty that keeps overshoot within that tolerance while preserving local prediction across preselected coarse and fine features. Score on a different set of LEDs or a separate capture. Use a synthetic complex object with known fine features and uniform areas to quantify how often the rule erases real detail or adds structure.
