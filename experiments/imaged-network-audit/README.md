# What the frozen inverse learned

## Training provenance

I matched the July weights against the 10,000-update expanded model by SHA-256. I verified the 2,048 unique manifest entries and regenerated the first image in each family, matching all eight hashes. Replaying the patch sampler reproduced the saved per-scene counts exactly. Of 100,000 patch draws, 12,622 came from repeated-stripe scenes and 12,428 from mixed scenes. These counts describe the parent images. A particular crop may miss the stripes entirely.

The generator samples two or four to seven parallel lines with periods from 8 to 33 object pixels. A crop can contain three lines. The finest July period is about 15 pixels. The chart was used during project development, including in the design of the training distribution. The renderer used the July illumination geometry and fixed synthetic optics. Its training calls pass the generated phase and amplitude explicitly. Chart images, masks and chart scores never enter the supervised training objective.

[Examples](../July-training-scenes.png) · [Generator](../imaged-inverse-large/diversity.py) · [Training loop](../imaged-inverse-large/train_large.py) · [Audit](verify_training.py)

## Does the output depend on the dark-field measurements?

I used the existing noiseless simulator with 32 new base scenes, eight from each of four families without explicit gratings. I set the phase to zero and kept amplitude within physical bounds. For each base I added and subtracted the same random texture concentrated near the group 9.3 frequency. Its initial frequency range is 37–41 cycles per field, against 38.5 cycles for 9.3. A smooth window tapers the signal at the field boundary and slightly broadens its band. This reduces boundary effects from the tilted illumination. The first exploratory run without tapering had appreciable differences between the inner measurements near the field boundary and is retained separately.

For the tapered experiment, mean pairwise RMS differences before matching were 7.2 × 10⁻⁸ across 16 inner views and 2.5 × 10⁻⁴ across 81 outer views. I supplied the pair average in each of the 16 inner channels for both members. Only the 81 dark-field channels varied. Using all the unmodified measurements gave the same correlations to within 0.00001.

The response is half the difference between the two predicted amplitudes. The target is the injected texture. I scored the central 288 × 288 pixels of each 576 × 576 scene to isolate the interior. The unrelated control uses the texture from the next scene, wrapping around. Every response correlated more with its own texture. Mean correlations were 0.261 versus 0.006. The projection onto the true texture, divided by its squared norm, averaged 0.161. Mean relative RMSE of the change was 1.021, where predicting zero change would give 1. Only 11 of 32 cases beat that baseline. This is evidence of sensitivity with substantial distortion, under simulation. It does not establish accuracy of the real July reconstruction.

[Figure](../Outer-view-test.png) · [Scores](paired_probe.csv) · [Test code](signed_probe.py)

## Stripe strength and placement on the wide July field

I used the original floating-point arrays for the 360 × 360 camera region. Intensity is divided by the same clear area used in the full chart figures. The two pre-existing coordinate sets were translated by the change in crop origin only. I used the existing bar scoring routine over two periods and averaged the magnitude of the first Fourier coefficient, scaled to sinusoidal amplitude, across both orientations. This quantity uses reference white as its unit and is insensitive to the sign of the sinusoid. It is neither normalized to a sinusoidal input nor a calibrated MTF.

At 1,000 updates, the group 9.3 magnitude ratio of network + GD to original solver is 7.6 with the bright-field placement and 7.8 with the alternate placement. The corresponding counts of gaps brighter than both neighbors are 0 and 4 out of 4 for network + GD. Neither placement establishes the true locations. This illustrates why fine-pattern strength and spatial fidelity need separate tests.

[Figure](../July-stripe-strength.png) · [All measurements](modulation.csv) · [Analysis](modulation.py)
