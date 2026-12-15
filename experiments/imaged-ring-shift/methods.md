# Experimental details

[Study](README.md) · [Initial analysis plan](design.md) · [Reproduction](reproduce.md)

## A paired intervention

Each of the ten reconstructions uses the same complex transmission chart as the previous B and C synthetic fits. Its amplitude is 0.55 on clear glass and 0.000001 on opaque features. The chart includes a phase target, a mixed target, a tilted square and two squares with intentional bright rims. The plain-edge metric uses only the three unmodified axis-aligned opaque squares. Their 12 sides give paired measurements of one chart. They are not independent experimental replicates.

We retained [July split 0](split.json), including the on-axis frame in training. Training includes 1, 6, 9, 18, 27 and 36 images on rings 0, 1, 2, 4, 5 and 6. The 32 unseen frames have counts 2, 3, 6, 9 and 12 on rings 1, 2, 4, 5 and 6. Ring 3 and its dark exposure never enter the experiment. This is a simulation using the July angles. No measured image intensities enter the synthetic fits.

The numerical chart uses 144 sensor pixels and 576 object pixels per side. Frequencies are in equivalent cycles across 224 sensor pixels, the width of the earlier July crop. This preserves physical frequency when field size changes. The July width is about 92.92 µm under the nominal 2.7× magnification, 1.12 µm detector pitch and 525 nm wavelength. A native Fourier bin of the synthetic grid therefore spans 224/144 = 1.556 of the plotted units. One cycle in these units is approximately 10.76 line pairs/mm. A 40-cycle sinusoid has a period of 896/40 = 22.4 object pixels.

| Ring 2 placement | Shift radius | Nominal bright-field extent |
|---|---:|---:|
| Inward by 7.4 | 9.51 | 36.06 |
| Inward by 3.7 | 13.21 | 39.76 |
| Original | 16.91 | 43.46 |
| Outward by 3.7 | 20.61 | 47.16 |
| Outward by 7.4 | 24.31 | 50.86 |

The radius of the generating pupil is 26.55 cycles at NA 0.15. The earlier real-data analysis used the learned radius near 25.5, explaining the small difference in the original boundary. We rescale all ring 2 wavevectors by one factor. Their azimuths and train/test membership stay fixed. The on-axis image, all ring 1 and outer images, and the starting object match bit for bit. Moving 12 LEDs changes angular overlap and the information in those measurements as well as the extreme radius. The maximum radius is an envelope, and off-axis coverage varies with direction.

For a circular pupil we calculate the fraction of angles at each frequency inside each LED's shifted disk, then sum over the 81 dark-field training views. It peaks at 40.53 and stays above 95% of that peak from 34.31 to 48.27. The nominal outer extent is about 82.44. The pupil has a smooth edge and the tilted waves are sampled on a finite patch, so these geometric landmarks are approximate. The dark-field data are unchanged, yet their derivatives can change as the fitted object changes.

## Solver and checks

The forward operator propagates the complex field and averages the squared magnitude over each 4 × 4 block. Simulations are noiseless. All true gains equal one. True intensity offsets are 0.030 for the center and rings 1–2, 0.004 for ring 4, 0.002 for ring 5 and 0.0013 for ring 6. Pupil and offsets are fixed to these generating parameters in every run. Both treatments learn phase and sigmoid-parameterized amplitude. The free treatment also learns 97 independent log gains, all initialized to zero. The amplitude starts from the square root of the upsampled center intensity and phase starts at zero. The loss is mean squared residual in square-root intensity with floor 0.01, using full-batch AdamW at learning rate 0.1 and no weight decay.

A separate complex128 simulation tilts each object explicitly on the full 576² grid and averages intensities over detector pixels. We check all 129 original frames and all 48 additional distinct ring 2 frames. The fast implementation is checked against the pinned ImAGeD PyTorch model using gradient comparisons at initialization, loss recomputation at 200 and 1,000 updates, and unmodified held-out predictions. The table of held-out predictions uses true test gain and offset. The extra column held_global recalculates the predictions with the mean of the 16 inner training gains to check global scale. Prediction error with true calibration can be dominated by the global scale ambiguity in a free-gain fit. Compare changes under a frozen calibration or use the scale-normalized object diagnostics.

## Separating texture, edge shape and recovery of real structure

- **Peak height and spacing.** Divide each reconstructed intensity by its own mean on the original clear reference patch, columns 80–494 and rows 534–555. For each of the 12 edges, average the inner 45 pixels along the edge. The maximum at outward object pixels 0–13 minus one is overshoot. The minimum at 12–24 gives the trough. Average the individual measurements. We retain the corresponding peaks in units of generating white, the average profile and the area above white. Peak-to-trough distance on this finite interval is a geometric diagnostic. It does not uniquely determine a Fourier frequency.
- **Fine bars.** Compare the intensity of the reconstruction pixel by pixel against the known chart on each of the six group 9 regions. Report the mean of their six RMSEs and the projection onto the true bar modulation. The group 9 features span approximately 47.6–59.9 cycles. A high apparent bar contrast can coincide with ringing or misregistration.
- **Complex field.** Multiply the estimate by the single complex scalar that minimizes its squared distance to the true field. Compare Fourier coefficient RMS to true RMS within each band, cosine similarity, relative error and signed projection on truth. RMS close to one permits large errors in individual coefficients and phases.
- **Clear regions.** Use all pixels known to have clear amplitude and zero phase. Set the mask to zero up to 10 object pixels from any nonclear site or the crop boundary, then taper from zero to one over the next 12 pixels with a half cosine. Repeat with guards of 3, 18 and 26. Remove a weighted plane from the intensity error and Fourier transform the tapered residual. Divide squared magnitudes by window energy. Average per available Fourier mode in each rounded radial bin, apply a Gaussian of width 2 July cycles and find the maximum within 10–112. Report the difference of the 1,000- and 200-update images separately. A broad peak can change identity as competing components cross. Do not read individual bins as precise frequency estimates.
- **Signed edge contributions.** For each fit, fix the peak and trough positions at their step-500 values. The spatial mask is positive at each chosen peak strip and negative at the white reference or trough. Multiply the intensity error transform by the conjugate mask transform, take real parts and sum by annulus with the FFT normalization. Summing all bins must reproduce the direct spatial statistic. This is a decomposition of *intensity*. The field spectrum used in the following interventions is a different quantity.

## Additional tests prompted by the first results

We edited the **complex object** after fitting, without optimizing anything again. Frequencies are rounded to the nearest July unit. Removing 83+ means zeroing coefficients at rounded radii ≥83. We repeated the edit at 90 and 113. To restore a band, substitute its actual complex coefficients from the truth after aligning global phase and scale. More selective controls repair only the total band RMS, the individual magnitudes or the individual Fourier phases. Use the same white normalization and find the peaks again after the edit. Measurement checks keep the fitted pupil and calibration frozen, map any true coefficients back to the scale of the fitted field, and separately report held-out error and error after excluding the outer 16 detector pixels. A filtered image is a diagnostic counterfactual. It is not a new optimized solution.

Truth with 83+ removed is a separate reference for the ringing introduced by a sharp numerical cutoff. In particular, a reduction after removing 83+ does not establish that all its coefficients are false. The exact target contains real high frequencies and an abrupt cutoff itself produces ringing. The July control repeats the identical edits on the four previously saved original fits, using their original white reference and three original edge strips. July has no known complex truth. No phase restoration is possible there.
