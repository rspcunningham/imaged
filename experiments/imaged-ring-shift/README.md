# Does the bright-field boundary set the halo frequency?

[Interactive comparison](viewer.html) · [Experiment design](design.md) · [Detailed methods](methods.md) · [Reproduction and data](reproduce.md)

We moved ring 2 through five radii while holding all dark-field illuminations fixed. For each position we generated new noiseless images of the same known target, then used the matching forward model to reconstruct it twice. Both fits learned amplitude and phase. One had the exact LED gains. The other learned each gain separately. The pupil and backgrounds were correct throughout. All ten runs used 97 training LEDs, 32 unused views and 1,000 full-batch updates, with ring 3 removed.

**The early clear-area texture responds to the position of ring 2. The large bright rim persists even with correct gains.** The results below separate three observations. Spatial frequency in clear patches, Fourier contributions to peak intensity, and errors in the recovered complex field are different measurements.

![Frequency and peak height across all five positions](overview.png)

### Reading the geometry

Frequencies refer to the physical span of the 224-pixel July crop, even though the smaller synthetic chart uses 144 sensor pixels. The synthetic generating pupil has radius 26.55 cycles. The extreme bright-field radius moves from 36.06 to 50.86. The geometric dark-field coverage maximum stays at 40.53, with at least 95% of its peak from 34.31 to 48.27. Its breadth limits what one can infer from a single coincident peak. See [geometry](tables/geometry.csv) and [angular coverage](tables/coverage.csv).

### What changes in the fitted chart?

| Bright-field limit | Clear peak at 200, known / learned | Clear peak at 1,000, known / learned | Overshoot at 1,000, known / learned | Group 9 RMSE at 1,000, known / learned |
|---:|---:|---:|---:|---:|
| 36.06 | 38 / 37 | 81 / 77 | 52.2% / 43.5% | 0.370 / 0.343 |
| 39.76 | 39 / 39 | 77 / 78 | 52.9% / 44.1% | 0.357 / 0.337 |
| 43.46 | 45 / 45 | 80 / 77 | 53.4% / 45.1% | 0.372 / 0.346 |
| 47.16 | 46 / 46 | 81 / 77 | 54.4% / 47.3% | 0.389 / 0.368 |
| 50.86 | 47 / 47 | 82 / 77 | 53.8% / 47.1% | 0.366 / 0.373 |

The primary clear-region mask excludes the first 10 object pixels next to nonclear regions or crop boundaries, then tapers over 12. The fitted starting field and dark-field captures are identical across conditions. Moving only ring 2 shifts the dominant early texture by 9–10 cycles over a 14.8-cycle intervention. It does not track the geometric envelope one for one.

At 1,000 the clear patches have several competing peaks. A wider guard sometimes brings back the lower-frequency component. The primary spectrum of the change from 200 to 1,000 peaks at 74–76 across the ten runs. The strongest positive contribution to *rim height* is at 88–89 cycles at 1,000. This last statistic decomposes the intensity error, including phase, at the locations selected at step 500. Intensity can contain beat frequencies outside the nominal support of the complex field.

![Clear power across positions, gains and updates](spectra.png)

The mean peak-to-trough distance at 1,000 stays between 15.83 and 16.08 object pixels. This spacing is measured in fixed windows and is only a proxy for wavelength. The synthetic chart does not reproduce the July late spacing of about 10 pixels.

### What gains explain

Relative to each fit's own white patch, mean overshoot with known gains grows from 49.1% to 53.3%, a rise of 4.2 percentage points. With learned gains it grows from 34.7% to 45.4%, a rise of 10.7 points. Learning gains changes the trajectory and gives larger late growth, yet the normalized rim is lower at both checkpoints. Fixing gains is insufficient to remove the artifact. The mean ratio of dark-field to bright-field training gains moves from 1.150 to 1.017.

The reference matters. Against the generating white intensity, the peak with learned gains is 70.8% above white at 1,000. The same fits measured against their own white patch give 45.4%. This difference includes the overall object-brightness ambiguity. We use the latter measure for halo shape, as in July.

![Peak height, spacing, group 9 recovery and scale](detail.png)

After global complex alignment, the 37–60 band has 0.994–1.008 times the correct RMS at 1,000. There are errors in individual coefficients. The average cosine similarity with truth is 0.858 for known gains and 0.836 for learned gains. The 61–82 band runs high by 9.5% and 14.1% on average. Above the outer limit, the recovered spectrum has substantial energy with very little alignment to the true target, with mean cosine similarities of 0.067 and 0.098. [All bands](tables/bands.csv)

### Intervening directly on the spectrum

![Matched Fourier edits and edge results](repairs.png)

For the following check I froze the fits at 1,000 updates, changed selected complex field coefficients and remeasured the image. Mean values pool the ten synthetic fits.

| Edit | Overshoot | Group 9 intensity RMSE |
|---|---:|---:|
| Original | 49.4% | 0.362 |
| Correct only the scale of 37–60 | 49.3% | 0.362 |
| Replace all of 37–60 with truth | 51.2% | 0.357 |
| Zero 83+ | 25.5% | 0.311 |
| Restore only Fourier phases at 83+ | 20.0% | 0.232 |
| Restore true complex coefficients at 83+ | 5.2% | 0.126 |

The last two interventions require knowledge unavailable on the microscope. The generating chart has real structure at 83+ cycles. Removing that structure even from the true object gives about 20.3% overshoot on these squares. That result is consistent with Gibbs ringing. The reconstruction's extrapolated coefficients often make the rim substantially worse than an ideal low-pass reconstruction. A nearly correct RMS in 37–60 does not guarantee correct reconstruction, and the presence of a gain ambiguity in that band does not explain the whole artifact. [Edit scores](tables/edits.csv) · [Oracle substitutions](tables/hybrids.csv)

The measurement penalty can be small even when the image changes substantially. In the five known-gain fits, removing 83+ changes the mean held-out loss from 4.437 to 4.453 × 10⁻⁶. The mean rim falls from 53.3% to 25.6%. Inserting the correct coefficients instead gives 4.437 × 10⁻⁶ and 5.2% overshoot. The held-out LEDs share the same nominal bandwidth, so they cannot certify the extrapolated detail.

### How much transfers to July?

The most important limitation is the behavior of the real chart. Applying the same 83+ deletion to the saved July fits **increases** the late rim from 71.7% to 80.0%. A separate [July Gibbs calculation](../imaged-july-gibbs/README.md) uses the actual 97 pupil positions, fitted radii and target bar widths. It tests the difference between truncating the true spectrum and truncating an already fitted reconstruction. No real-data fit was retrained here. The opposite effect of the field edit and different late spacing caution against attributing the July halo to the synthetic mechanism.

The data are measurements on a single synthetic chart, one angular split and one solver configuration. At matched update counts the loss, the group 9 error and the halo height can rank the fits differently. No validation view or ground-truth edit entered training.

[Combined comparison table](tables/comparison.csv) · [Individual edge profiles](tables/profiles.csv) · [Held-out scores by ring](tables/held_by_ring.csv) · [Controls and reproduction](reproduce.md)
