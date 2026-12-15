# What drove the tiny July gains?

The single near-zero gain in each chart-constrained reconstruction comes from a conflict between the imposed geometric mean and the training data. That conflict does not identify a failing LED. Its relation to the original free-gain halo is a separate question.

![Gain profiles and the geometry-only fit](gains.png)

## Two different assumptions

The [geometry calculation](../imaged-july-radiometry/geometry.py) assumes parallel LED and specimen planes at constant separation h, identical Lambertian emitters and no angular vignetting. For incidence angle θ, the path length is h/cos θ. Inverse-square dilution gives cos² θ, and emission and incidence contribute one cosine each. The nominal relative irradiance is proportional to cos⁴ θ. The [fit](../imaged-july-radiometry/fit_gain.py) fixes only three differences between mean log gains. All individual gains can move within each ring. The geometric means of rings 4, 5 and 6 are 0.930, 0.885 and 0.820 times the bright-field geometric mean on split 0. Only this split was run under that assumption.

In that fit ring 4 LEDs 03 and 15 sit at opposite nominal positions. Their gains differ by a factor of 35.2. The mean measured intensity of the two input images, including background, differs by a factor of 5.06. Neither ratio measures lamp power directly. The directional variation also exists in the free fit. The more extreme collapse below occurred under the separate chart-derived targets.

## What each training exposure favors

I replayed the saved objects and pupils through the original PyTorch forward model. Its losses matched the saved training objectives to within a relative tolerance of 0.00002 at all 27 checkpoints. Then I froze the object and pupil and optimized only the positive gain and nonnegative background of each ring 4 image independently, using the original stabilized square-root loss over that crop. The gain is scaled to the saved bright-field geometric mean. The two-variable loss is convex in linear intensity gain and background. I used the existing solver with a stationarity test. No chart, edge or resolution information enters this diagnostic.

| Split | LED | Saved gain | Independent optimum | Reduction in this frame’s loss | Saved ring mean | Independent ring mean |
|---|---|---:|---:|---:|---:|---:|
| 0 | 04-03 | 0.000000906 | 0.1330 | 6.41% | 0.398 | 0.771 |
| 1 | 04-03 | 0.0003704 | 0.1273 | 5.53% | 0.440 | 0.609 |
| 2 | 04-03 | 0.00004625 | 0.1345 | 5.26% | 0.431 | 0.671 |
| 3 | 04-05 | 0.0001387 | 0.2091 | 21.77% | 0.480 | 0.721 |

Each row concerns one training LED in a chart-constrained fit at 1,000 steps. For split 0 the other 17 gains were all within 0.003% of their independent optima. In the geometry run the saved gain for 04-03 was 0.157 and its individual optimum was 0.143. In the free split 0 fit the two values were both 0.128 to three decimals.

## What happens at the same prescribed mean?

Take the 18 independent optima with geometric mean M and let the target be T. Either multiply every gain by T/M or multiply a single gain by (T/M)¹⁸. Both satisfy the same constraint. I refit each background after each change, tried all 18 choices of single LED, and held the field and pupil constant. These constructed solutions do not exhaust all possible allocations.

On split 0, assigning the correction to 04-03 predicts 9.06235 × 10⁻⁷. The saved value is 9.06211 × 10⁻⁷. Relative to the independent optimum the ring loss penalty is 0.19% for that one-LED change versus 19.45% for a uniform rescaling. As a gain tends to zero the model approaches a constant image, so the loss stops growing while the log gain can decrease indefinitely. The derivative with respect to log gain also vanishes in that limit.

On split 3, assigning the change to 04-10 restores 04-05 to 0.209 and reduces the ring loss by 1.53% compared with the saved fit while maintaining its target. The optimizer's choice of LED can depend on its trajectory. These tests are conditional on the saved object and pupil. They neither measure true illumination nor explain the whole halo.

## Reproduction

Use the sibling folders from the [full experiment archive](../imaged-july-radiometry-full.zip). Run from this directory. The prediction script uses PyTorch and the original model dependencies. The remaining scripts use NumPy, pandas, SciPy and Matplotlib.

```bash
scratch=$(mktemp -d)
python predict.py "$scratch"
python profile_gain.py "$scratch"
python compare.py "$scratch"
python figure.py
```

[Per-image profiles](gain_profile.csv) include the training flag. The other images are profiled on their own full frame for inspection only and do not count as prediction tests. [Constraint comparisons](allocations.csv) use training pixels only.
