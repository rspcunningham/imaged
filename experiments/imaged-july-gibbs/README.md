# Can a sharp synthetic aperture account for the July halo?

**A sharp cutoff creates a bright rim even with perfectly recovered in-band coefficients. Its predicted rim is much smaller than the July reconstruction and the next trough arrives sooner.** The test compares a particular optical mechanism with the existing July fits. It does not assign a causal fraction of the observed halo to that mechanism.

![Edge comparison and training trajectory](comparison.png)

## The prediction for a single edge

Take an opaque-to-clear step with zero phase and unit amplitude on the clear side. A hard, symmetric cutoff at spatial frequency f leaves a field

$$
A(x)=\frac12+\frac{\operatorname{Si}(2\pi f x)}{\pi},\qquad I(x)=|A(x)|^2.
$$

This is the Gibbs phenomenon for a sharp field step. The first peak is at 1/(2f) and the next minimum is at 1/f. Field amplitude reaches 1.08949, so **intensity reaches 1.18699**. The following minimum has intensity 0.90518. Increasing the bandwidth moves the oscillations closer to the edge. The first peak of a continuous isolated step has the same fractional height for every nonzero cutoff.

The mean July outer radius at 1,000 updates was 81.392 cycles per 896 object pixels. The peak and trough of the ideal step are therefore 5.50 and 11.01 pixels from the edge. Integer sampling moves the measured ideal peak below the continuous maximum. The 8.95% amplitude overshoot is distinct from the 18.70% intensity overshoot. A finite bar or a finite train of bars need not have either value.

## Matching the real geometry

For each of four July splits and for each of 200, 500 and 1,000 updates, I formed the union of the 97 circular pupil disks centered at the negative illumination wavevectors. I used the fitted pupil radius at that update and the archived LED positions. Ring 3 is excluded. All field coefficients inside that union are taken directly from ideal zero-phase targets. Coefficients outside are set to zero. I then transform back and square the magnitude. This is the ideal recovery implied by a pure hard truncation. The actual nonlinear inverse problem can recover different values inside this support and can also infer coefficients outside it.

The three features are a square with an estimated 88-pixel side and the two horizontal USAF bar triplets from group 8, elements 1 and 6. The nominal opaque widths are 18.83 and 10.57 object pixels at 2.7×, with lengths five times their widths. These dimensions assume a perfect target and its nominal magnification. I evaluated the Fourier series of the continuous rectangles on a box twice the crop width and averaged intensity along strips of the original widths, 60, 64 and 47 pixels. The main ideal controls use isolated features. The real comparison uses the three original strips and the same white reference as the July analysis. The exact material transmission, sample phase and edge positions are unknown.

| Updates | Mean outer radius | Ideal peak above white | July peak above white | Ideal gap | July gap |
|---:|---:|---:|---:|---:|---:|
| 200 | 81.45 | 16.34% | 28.38% | 5.58 px | 12.00 px |
| 500 | 81.37 | 16.35% | 48.92% | 5.67 px | 10.92 px |
| 1,000 | 81.39 | 16.35% | 71.75% | 5.67 px | 10.08 px |

I used the highest point at outward pixels 0–13 and the lowest subsequent point through pixel 24. The next dip for the full-aperture model often occurs near pixel 11, so the earlier trough window of 12–24 could miss it. The original-window results remain in the old_dip column. At 1,000 updates the new dip metric gives 8.04% below white for the ideal target and 37.95% for July. The original July window gives 37.88%. Each entry averages the individual observations across the three features and four angular splits. They are measurements on one chart. The first figure centers curves at their peaks before averaging to make the gap visible. This avoids reliance on precise registration of the real and ideal boundaries.

![Profiles without peak alignment](features.png)

| Feature at 1,000 updates | Ideal overshoot | July overshoot |
|---|---:|---:|
| Square | 16.6% | 50.8% |
| Group 8, element 1 | 18.4% | 91.2% |
| Group 8, element 6 | 14.1% | 73.3% |

## Checks on the interpretation

- **Aperture shape.** At 1,000 updates an ideal circular disk at the outer radius gives 16.32%. A soft support mask built from the maximum of the shifted sigmoid pupils, each with a 0.5-bin edge width, gives 16.38%. The hard union gives 16.35%. These are support approximations, with no fit to measured profiles.
- **Size and layout.** Varying feature scale by ±6% and bar duty from 45% to 55% gives less than 26% overshoot in every individual full-aperture test. Increasing the Fourier box width from twice to three times the crop changes mean overshoot by less than 0.01 percentage point. Rendering the 18 nearby bar patterns and square together gives 15.92% at 1,000 updates. The layout omits chart labels, dirt and distant groups.
- **Peak selection.** Smoothing every profile with the same 1.5-pixel Gaussian gives 10.4% ideal versus 60.1% July at 1,000 updates. Normalizing July by the last 10 pixels on each strip instead of the reference patch gives 82.7% with no smoothing. A different white reference changes the exact number but leaves the discrepancy.
- **Inner radius.** Cutting ideal features at the bright-field envelope alone gives a 10.92-pixel gap at 1,000, much closer to July's 10.08. But this control peaks near pixel 10.67 and predicts 27.2% mean overshoot. The real peak is near pixel 4.58 and its height is 71.75%. A single smaller cutoff does not reproduce the pattern. The gap converted as though the oscillation were sinusoidal gives about 44 cycles, but the profiles contain multiple scales.
- **Projecting the fitted July field.** I also took the original learned complex fields and imposed the same hard union of 97 pupil disks on their discrete Fourier coefficients. After recomputing the original white normalization, the 1,000-update overshoot increased from 71.75% to 77.97%, and the mean gap remained 9.83 pixels. This differs from the simpler circular cut in the [ring 2 experiment](../imaged-ring-shift/README.md). The original reconstruction has a strong in-band rim under this projection. A finite cutoff alone cannot determine its height.
- **Limits.** The near-constant aperture does not preclude growth while optimization fills in supported frequencies. The critical discrepancy is how much larger and broader the final rim is than the prediction using exact ideal target coefficients. The real data could also contain genuine edge structure, phase, calibration error or optical effects that are absent from this idealization. No step in this calculation proves a particular forward-model error.

## Reproduction

The self-contained part uses Python with NumPy, SciPy, pandas and Matplotlib. The saved input tables and LED coordinates come from the [July comparison](../imaged-july-comparison/README.md). Run the following in this directory.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python gibbs.py
python plot.py
# Optional real-field projection and chart-layout check using sibling July fits
python apply.py
```

[Primary summary](tables/summary.csv) · [Individual observations](tables/gibbs.csv) · [Profiles](tables/profiles.csv) · [Dimension sweep](tables/sensitivity.csv) · [Larger Fourier box](tables/larger_box.csv) · [Projected fields and layout](tables/reprojected.csv)
