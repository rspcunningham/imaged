# How much of the measurement model should we learn?

*An experimental plan for an ML paper using ImAGeD*

A useful contribution would be a decision rule for estimating one unknown image from a set of imperfect measurements. When does sharing an additive correction across views protect detail, and when should each view have its own parameter? Fourier ptychography makes that question testable on real data because the target contains both known frequencies and regions where there should be no texture.

## The pilot

I reran the [July study](https://huggingface.co/datasets/rspcunningham/imaged-data/tree/main/20260728-122052-usaf-g9) with four versions of the additive background. Each run saw the same 145 frames and used 200 optimization steps on the same 224 × 224 sensor crop. Every version learned the object, pupil and LED gains. This separates the background effect from the other changes in the [essay comparison](https://github.com/rspcunningham/imaged/blob/683f0ef2e269ab252b74e49aa83eedc7a52e2dfd/figures/naive.py).

| Background | Training loss × 1,000 | White patch variation | Group 8 response | Group 9 response |
|---|---:|---:|---:|---:|
| Zero | 0.849 | 10.28% | 0.492 | 0.198 |
| Fixed at initialization | 0.766 | 9.51% | 0.423 | 0.160 |
| Learned for 7 radial groups | 0.774 | 7.91% | 0.476 | 0.130 |
| Learned for 145 LEDs | 0.728 | 7.96% | 0.497 | 0.136 |

White patch variation is standard deviation divided by mean intensity. The last two columns are median amplitudes fitted at the known bar frequencies, normalized to the mean of the white patch. Group 9 has the finest bars. See the [methods](imaged-pilot/README.md) and [comparison](imaged-pilot/results/comparison.png) for details.

**The most informative comparison is seven offsets versus 145.** Fitting a separate background for each LED lowered training loss by about 6% relative to sharing by ring. White-patch variation was nearly the same. That observation motivates a test of parameter sharing. It does not prove the two reconstructions are equally accurate.

The learned per-LED model reduced flat-region variation by 23% relative to zero background with similar group 8 response. Its median group 9 response also fell. The pilot cannot distinguish suppressing false periodic texture from suppressing real detail. The same uncertainty applies to the essay's claim that a uniform background cannot take signal away from the sample. A constant can explain a real change in mean intensity. A known object in simulation gives a way to measure the cost.

## Where the contribution starts

[Claveau et al. (2020), Fig. 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC7771892/) already demonstrate how a constant background under darkfield illumination produces spurious signal at the illumination wavevectors. They call its spatial pattern “orange peel.” They also compare background removal against preservation of fine structure. [Hou et al. (2018)](https://doi.org/10.1364/AO.57.001575) address per-angle background interference. [Yang et al. (2022)](https://doi.org/10.1364/BOE.456380) jointly estimate several system parameters and [Chen et al. (2025)](https://pmc.ncbi.nlm.nih.gov/articles/PMC12234902/) fit a differentiable imaging model under multiple uncertainties.

For ML readers, use [Guan et al. (TMLR 2024)](https://openreview.net/forum?id=XHEhjDxPDl) as a starting point. They learn an instance-specific residual in the forward model. Here, the experimentally accessible question is how the **sharing structure** of the correction affects what we infer about the object. The solver estimates a separate object for each acquisition. Describe this as per-instance optimization and reserve any claim about CNN priors for a matched comparison.

## Minimum additional experiments

1. **Run one controlled comparison on two acquisitions.** Use July for development and freeze settings before the September gain-1 run. Both are green group-9 target acquisitions at 2.7× magnification and nominal NA 0.15. Register the same bars using the central capture and lock the coordinates before comparing reconstructions. Report the two runs separately. Changes in gain, exposure and framing make this a robustness check. They prevent attribution to gain alone.
2. **Add two controls that answer different questions.** First, shuffle the LEDs into groups with the same seven sizes, keeping the center fixed. Use several fixed permutations. If true rings beat shuffled groups, the grouping carries information beyond the parameter count. July’s outer rings also have different exposures, so check this result in simulation with a common exposure before attributing it to geometry. Second, compare against a strong fixed correction. Estimate the offset for each darkfield image from a predetermined structure-free area, clip that estimate at zero, and hold it fixed in the forward prediction. Reserve separate regions for scoring. Apply identical dark subtraction, object parameterization, learned gains, pupil, optimizer and step budget. For the paper, run the full 416 × 416 patch. Store the complex objects, actual fitted backgrounds, gains and radius. The existing solver returns objects and pupils but discards the fitted backgrounds and gains.
3. **Make a small synthetic test with an answer key.** Use the [full-grid simulator](https://github.com/rspcunningham/imaged/blob/683f0ef2e269ab252b74e49aa83eedc7a52e2dfd/src/imaged/core/synthetic.py) on a known bar target and one textured object with the July illumination geometry. Add either no background, an offset shared by ring, or one varying by LED. Match the average offset and noise budget across the nonzero conditions. Use the same noise realizations across methods and show paired variability over several draws. Evaluate intensity error after one global scale alignment, including error restricted to the high frequencies within the sampled passband. The zero-offset condition tests whether an unnecessary correction harms recovery.
4. **Separate real and false detail.** On the real data, report both bar orientations and flat black and white power over a common physical frequency range. Use the [existing resolution criterion](https://github.com/rspcunningham/image-eval/blob/v0.2.1/src/image_eval/mtf_results.py) on the fundamental frequency of each element. The code requires MTF greater than both 0.1 and three times the flat-region estimate. Report the highest contiguous element that passes in both orientations. The published trend also includes harmonics. Its endpoint alone cannot establish the smallest resolved bar. Save the evaluation JSON so the Swift-dependent Mac build is unnecessary for inspecting results.
5. **Choose the claim from the results.** If one number per ring matches one per LED on reconstruction quality, lead with that simplification. If per-LED fitting wins only when the injected error varies by LED, report that boundary. If random grouping matches true rings, temper claims about geometry. If a fixed correction ties the learned version, the useful result may be when calibration suffices. If none of those effects replicates and there is no reliable difference from simple correction, avoid a method claim.

For a journal submission, consider adding spatially varying backgrounds and a matched image-prior baseline, or a second inverse problem with the same sharing question. For a predictive validation test, hold out blocks within each view, excluding them from initialization, normalization and fitting. If withholding an entire LED, its free gain and background cannot be known without further calibration. Never fit them on the pixels used for scoring.

## Six-page version

- **Page 1** opens with the artifact and the question. Name the closest work and show the failure at equal measurement count.
- **Page 2** defines the estimator, the corrections and what is shared. Express the forward model in one equation. Explain why a spatial constant can still absorb the mean of a real signal.
- **Page 3** describes the real acquisitions, the synthetic interventions and the metrics.
- **Pages 4 and 5** give one controlled comparison figure, one synthetic error plot, a small table by acquisition and a short discussion of where the result fails.
- **Page 6** is reserved for references. Fit conclusions and any required disclosure into the venue format.

Skip the long optics primer, hardware revisions, full-field stitching, color, 3D and biomedical validation. Keep the original single-LED comparison as motivation. The main evidence should compare algorithms given the same 145 observations.

## Data and release checks

The [data release](https://huggingface.co/datasets/rspcunningham/imaged-data) contains ten manifests, nine for resolution targets, including three channels from one RGB session. Count acquisitions separately from independent scenes. The dataset card warns that per-frame normalization appears to have lost the group-7 target’s relative LED brightness. The October manifests list 152 frames at 4 s each, amounting to 608 s of exposure, yet their recorded durations are about 179 s and 395 s. Verify the actual exposure units and acquisition logs before using this as an exposure study. The defocus manifest also records NA 0.18. July and September avoid these metadata issues.

## Submission choices checked on 13 December 2026

- [Canadian AI 2027 short paper](https://www.caiac.ca/en/conferences/canadianai-2027/call-papers) is the shortest concrete route. The deadline is 12 February 2027, 23:59 AoE. Six pages include references, with an optional two-page technical appendix. The call lists PMLR publication, double-blind review, an AI usage disclosure and an in-person poster in Toronto. Disclose substantive use of AI-assisted analysis or code if using this pilot.
- [Transactions on Machine Learning Research](https://jmlr.org/tmlr/) reopens on 4 January 2027. Its [criteria](https://jmlr.org/tmlr/acceptance-criteria.html) favor clear, well-supported findings of interest to ML researchers. Broaden the test if the result only explains one instrument. The [FAQ](https://jmlr.org/tmlr/faq.html) permits work on author websites outside formal proceedings. Keep the submission anonymous. Its [originality policy](https://jmlr.org/tmlr/editorial-policies.html) excludes expanded versions of archival conference papers.
- [IEEE MLSP 2027](https://2027.ieeemlsp.org/) is a specialist alternative in Uppsala, 13–16 September. The [2026 call](https://mlsp26.ieeesps.org/call-for-papers/) included domain-aware processing and six-page IEEE Xplore papers. The 2027 landing page does not yet confirm the paper rules or deadline.
