# The July chart and the source of the bright rim

[Research timeline](SITREP.md) · [Interactive comparison](viewer.html) · [Edge profiles](edges.png) · [Spatial frequencies](frequency.png) · [Reproduction](reproduce.md)

**The large synthetic improvement did not transfer to the joint July fit.** Direct amplitude plus a smooth start improved all four splits at 200 updates. By 1,000, the benefit had disappeared. The bright rims grew in both versions while global held-out error remained nearly the same. The new evidence points to several spatial scales and to an interaction with outer LED gain estimation.

## The comparison

We used the same July 28 resolution chart, excluded all of ring 3 and its dark image, and retained the 97 training and 32 held-out views per split. Each fit used full-batch AdamW with zero weight decay and learned phase, pupil, per-LED gains and per-LED nonnegative backgrounds. The direct version updates physical amplitude and projects it into [0, 1]. The smooth start caps the central image amplitude at the white patch RMS and blurs it once with a five-pixel Gaussian. Neither constraint refers to the known location of opaque pixels. The direct amplitude learning rate and epsilon were scaled to match the original update near half transmission. See the [design](design.md).

![Same scale reconstructions from the first split](comparison.png)

| Updates | Fit | Rim | Trough | Held out | Edge regions | Fine bars | Bar response |
|---:|:---|---:|---:|---:|---:|---:|---:|
| 200 | Original | 28.4% | 22.1% | 0.8281 | 0.7814 | 0.4233 | 0.159 |
| 200 | Direct + smooth | 22.5% | 19.5% | 0.8268 | 0.7889 | 0.4209 | 0.171 |
| 500 | Original | 48.9% | 29.9% | 0.8199 | 0.7827 | 0.3700 | 0.330 |
| 500 | Direct + smooth | 44.4% | 28.2% | 0.8200 | 0.7867 | 0.3754 | 0.349 |
| 1,000 | Original | 71.7% | 37.9% | 0.8205 | 0.7926 | 0.3741 | 0.413 |
| 1,000 | Direct + smooth | 74.4% | 39.1% | 0.8207 | 0.7923 | 0.3749 | 0.430 |

The four-split means use the original three horizontal strips. The rim is peak intensity above the white reference averaged over the three edges. The trough is the mean deficit below white. The next three columns are held-out square-root intensity MSE × 1,000. Test gains and offsets use separate calibration pixels. Fine bars cover the six group 9 rectangles on 108 outer-ring LEDs. Response is the within-split median sinusoidal coefficient at the nominal group 9 frequencies, averaged across splits. Higher contrast can result from ringing.

The direct method reached each original 1,000-update training loss in 904–970 updates. At those matched losses its average overshoot was 71.6%, versus 71.7% originally. Its change on the four splits ranged from −4.6 to +6.5 percentage points. At fixed 1,000 updates it moved the halo by −1.2, +8.7, +3.8 and −0.8 points. Both comparisons give little support for a general improvement. [Loss-matched pairs](tables/equal_loss.csv)

### How much do individual test LEDs matter?

| Measure at 1,000 | Lower with both changes | Pooled change | Median LED change | Omitting one LED at a time |
|:---|---:|---:|---:|---:|
| Global | 62 / 128 | +0.03% | +0.07% | −0.10% to +0.24% |
| Three edges | 71 / 128 | −0.04% | −0.20% | −0.17% to +0.08% |
| Group 9 under outer LEDs | 55 / 108 | +0.21% | −0.24% | −1.22% to +0.70% |

Each average can change sign when a single measurement is left out. All measurements remain in the main results. These are four overlapping fits of one target. The 128 held-out LEDs represent different views of that target.

![Across-split changes](diagnostics.png)

### Separating the two changes on split 0

| Fit at 1,000 | Rim | Trough | Held out | Edge regions | Fine bars |
|:---|---:|---:|---:|---:|---:|
| Sigmoid, original | 67.7% | 37.3% | 0.6881 | 0.7784 | 0.4199 |
| Direct, original | 70.9% | 38.6% | 0.6887 | 0.7723 | 0.4089 |
| Sigmoid, smooth | 62.6% | 34.8% | 0.6891 | 0.7816 | 0.4449 |
| Direct, smooth | 66.5% | 38.9% | 0.6904 | 0.7739 | 0.4282 |

With the same start, direct amplitude increased overshoot in both comparisons. With the same representation, smoothing reduced overshoot but worsened predictions over group 9. The individual changes were tested on this one split only. [Early crops](early.png) · [Late crops](factorial.png)

![The three measured profiles in the first split](edges.png)

## Does the rim have a fixed spatial frequency?

**The evidence favors a characteristic length scale over simple proportionality to feature size. A single sinusoidal frequency is too strong a claim.** There are three different measurements here. Peak-to-trough distance estimates the local shape, the blank-patch spectrum measures texture away from bars, and the Fourier decomposition measures what actually adds to the edge contrast.

![Frequency measurements](frequency.png)

### 1. Spacing near individual features

In the supplied fold-0 plot, the maximum is at +7 and the minimum at +19, yielding an effective period of 24 object pixels. With 1.12 µm sensor pixels, magnification 2.7 and a fourfold object grid, this is six sensor pixels, 2.49 µm or about 402 line pairs/mm. At +16 the intensity is 0.817, very close to 0.813 at +19. A light Gaussian smoothing and quadratic extrema interpolation give 21.6 pixels. A single half-cycle is imprecise.

To test scale dependence, I located the outside edges of all 18 group 8 and 9 patterns. I fitted a sinusoid of the nominal pitch to the central half-length of each region in the original 500-update image averaged over splits, used its phase to register the central dark stripe and held the resulting coordinates fixed. Of 36 flanks, 10 have 36 clear pixels before another feature. The analysis uses both orientations and six distinct pitches from 14.95 to 37.67 pixels. The bar geometry and exclusions are in [flanks.csv](tables/flanks.csv).

The estimate doubles the distance from the first prominent exterior peak above white to the following prominent dip below white. The primary profiles use a Gaussian with σ = 1.5 pixels. Extrema require prominences of 5% and 3% of white, respectively, and the drop must be at least 8%. We average normalized profiles over the four fits before finding extrema.

| Solver | 200 updates | 500 updates | 1,000 updates | 1,000 central 50% |
|:---|---:|---:|---:|---:|
| Original | 20.5 px (6/10) | 16.5 px (9/10) | 15.5 px (10/10) | 14.4–17.1 px |
| Direct + smooth | 22.2 px (7/10) | 18.8 px (8/10) | 15.3 px (10/10) | 14.0–17.4 px |

Values are medians among detected flanks. The set changes with update count, so these are descriptive. At 1,000, holding out an entire bar pitch at a time, the original solver's prediction RMSE was **1.72 pixels for constant period versus 5.12 for period proportional to pitch**. Direct plus smooth gave 1.68 and 5.12. Each pitch counts once. The 28-pixel clearance check yielded 14 detectable flanks across eight pitches and the same median to one decimal place. Varying σ from 1 to 2.5 left the original median between 15.4 and 16.3. The fixed-period model is a useful approximation. The variation across fits, orientations and edges is real.

### 2. What else has the same scale?

I subtracted the 200-update normalized intensity from the 1,000-update intensity in two separated clear patches of 180 × 184 pixels, removed a plane, applied a two-dimensional Hann taper and computed radial power per Fourier mode. Neither patch contains a bar. Frequencies below ten cycles per field were excluded from the peak search to limit broad gradients.

| Measurement | Cycles per 896-pixel field | Object pixels per cycle | Line pairs/mm |
|:---|---:|---:|---:|
| Added texture in white reference | 40 | 22.4 | 430 |
| Added texture in second patch | 42 | 21.3 | 452 |
| Maximum mean overlap of outer pupils | 41.25 | 21.7 | 444 |
| Edge of center and rings 1–2 support | 42.42 | 21.1 | 456 |
| Weaker shoulder in the white-reference spectrum | 57 | 15.7 | 613 |
| Ring 6 illumination shift | 55.89 | 16.0 | 601 |
| Outer synthetic aperture limit | 81.39 | 11.0 | 876 |
| Camera Nyquist | 112 | 8.0 | 1,205 |

The same two dominant peaks occur with both solvers. In the original and direct fits, individual splits peak at 39–41 and 41–44, respectively, for the two patches. The frequency resolution is only about five cycles per field before the additional broadening from tapering. The white-reference peak has a half-height range of 37–46. The optical landmarks near 41 and 42 are indistinguishable at this resolution. The computed outer coverage maximum is broad. The 57-cycle shoulder is about a quarter of the power of the main peak in the white reference. Its proximity to ring 6 is suggestive and less consistent across patches. Neither the four-pixel sampling grid nor the full synthetic aperture accounts for the dominant scale by a simple period match.

![Two-dimensional spectra and the shifted pupil geometry](spectra.png)

The 15–16 pixel first-lobe estimate at the later bar edges and the 21–22 pixel period in the blank areas measure different aspects of a mixed signal. The original three-strip mean at 1,000 gives about 19.2 pixels after smoothing. The longer exterior profiles have maximum average power near 45 cycles per field at 1,000, with substantial spectral broadening due to their short length. We cannot recover a unique sinusoidal frequency from these observations.

### 3. Which frequencies contribute to growing contrast?

I fixed each strip's peak and trough coordinates at the 500-update locations and measured the change there from 200 to 1,000. For each frequency I multiplied the complex Fourier coefficient of the intensity change by the conjugate Fourier coefficient of the measurement mask. Summing the real parts over each annulus with the FFT normalization gives signed contributions that add exactly to the measured change. This retains phase. A power spectrum alone cannot show which modes brighten an edge.

| Share of growth from 37–60 cycles per field | Original | Direct + smooth |
|:---|---:|---:|
| Peak-to-trough contrast, fixed positions | 64.1% | 65.1% |
| Peak above white, fixed positions | 44.6% | 46.9% |
| Peak above white, each step's own maximum | 52.0% | 50.7% |

These broad windows were examined after seeing the spectra. The contribution to contrast includes 29.9% at 37–46 and 34.2% at 47–60 for the original solver. The bands have unequal widths. The numbers are signed decompositions of the observed changes. They cannot be interpreted as causal fractions.

The earlier gain experiment provides a separate intervention. I used extrema from the shared 400-update state and measured the next 100 updates. With gains for rings 4–6 held, peak-to-trough contrast rose by 0.0378 white units. On release it rose by 0.0785. The difference was 0.0408, with 67.9% of the added contrast in the 37–60 band. The dominant blank-patch frequency stayed near 41–43 whether gains were locked or released. The gain freedom amplifies the rim. Its release is unnecessary for that scale to appear.

**The strongest candidate is a change in how the data constrain the object near the limit of the inner illuminations.** This is a geometric correspondence on one acquisition. Pupil support describes the complex field. The measured and displayed intensities mix frequencies. The actual measurements in blank areas had their strongest median normalized radial power at lower frequencies, 10–22 cycles per field depending on ring and patch. None of this establishes an incorrect optical model. A decisive follow-up would vary the inner illumination angles in a matched simulation, keeping the chart, sampling and optimization fixed, and test whether the texture peak moves with the predicted support limit. A blanket suppression of 37–60 cycles would overlap all three genuine group 9 frequencies.

### Numerical checks

All 33 scored model states were reprojected through the original PyTorch model. The maximum relative training-loss discrepancy was below 2 × 10⁻⁷. The original fold-0 replay reproduced the 1,000-update halo within 0.000011 percentage points. All 384 original per-LED scores at the three checkpoints matched the archived tables within numerical precision. [Audit](tables/audit.json) · [Methods and script guide](reproduce.md)
