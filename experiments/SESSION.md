# Research notebook

**[Start here for the latest cloud and Mac handoff](CONTINUE.md)** · [Mac report](mac-report/attention-range.html) · [Pooling results](imaged-probe/RESULTS.md)

December 13–15, 2026 · [Original essay](https://www.rspcunningham.com/imaging-is-learning) · [Starting source](https://github.com/rspcunningham/imaged/tree/683f0ef2e269ab252b74e49aa83eedc7a52e2dfd) · [July chart](https://huggingface.co/datasets/rspcunningham/imaged-data/tree/main/20260728-122052-usaf-g9)

## 1. Starting point and paper idea

The original reconstruction optimizes a complex object and a model of the camera until the images predicted under many illumination directions match the camera captures. We started by looking for a small ML paper built around this differentiable inverse problem. The first idea was to ask how much freedom to give the measurement model when only one scene is available. The [paper plan](imaged-paper-plan.md) discusses Canadian AI and TMLR among the routes considered. Verify submission information before using it. The [prior-art review](imaged-prior-art.md) found that holding out whole probe positions already has precedent. The more interesting claim concerns the limits of that validation, and how to separate good predictions from faithful reconstruction.

We kept the July 28 USAF resolution chart and green exposures as the main physical case. The dark and bright bars get progressively closer together. Group 9 element 3 is the finest evaluated pair of triplets. The two goals were to recover those bars and avoid creating halos on plain edges. Many experiments revisit one chart, so the chart is a development case. It cannot be treated as an untouched final test sample.

## 2. Unseen lights and background error

The [pilot](imaged-pilot/README.md), [original study](heldout-study.md) and [held-out protocol](imaged-heldout/README.md) tested additive background choices and withheld complete illumination directions. Ring 3 was subsequently identified as unreliable. The [clean rerun](imaged-no-ring3/README.md) excludes all sixteen illuminated images on that ring and its dark reference before preprocessing. Four angular splits each use 97 exposures for reconstruction and 32 for testing. Together they test all 128 retained off-axis lights once. In the calibrated score, a disjoint subset of pixels of a held-out capture estimates its brightness and background. That distinction matters for interpreting generalization to a new image.

Per-LED offsets lowered mean calibrated held-out error by 2.17% relative to a shared offset per ring and by 6.24% relative to no offset. The original ranking changed when ring 3 was removed. The [ring plot](imaged-ring-loss/README.md), [matched scoring analysis](imaged-gap/README.md) and [overfitting checks](imaged-data-check/README.md) show why a single mean hides the tail. Five captures accounted for about 47% of the original gap after matching the scoring rules. Good predictive performance on most views supports the fit. It leaves the correctness of specific reconstructed features unresolved.

## 3. What the extra updates do

The [long runs](imaged-stopping/README.md) followed four fits through 1,000 optimizer steps and recorded 212 checkpoints in the [viewer](imaged-stopping/checkpoints.html). From 200 to 1,000 updates, matched training error fell 4.34% and held-out error 0.92%. Mean excess edge brightness rose from 28.4% to 71.7%. Detail prediction around some fine features continued to improve. The work then shifted from selecting a stopping rule to explaining the rim.

Two [interventions](imaged-halos/README.md) helped distinguish reliance on the artifact from its physical origin. Removing the fitted excess brightness increased the held-out edge error by 8.3%. Regularizing brightness and spatial roughness reduced the rim to 10.8% but produced an unnatural dip and worsened other predictions. In [controlled restarts](imaged-edge-source/README.md), freezing the outer-light gains at step 200 slowed further halo growth by 37.5% through step 500 on the first split. From a shared state at 400 the rim rose by 2.26 percentage points when gains were held and 5.61 after release. Gains amplify the effect while some growth remains with them fixed.

## 4. Known truth and the matched simulator

[Six matched controls](imaged-synthetic/protocol.md) generated noiseless measurements and then used the same forward model for reconstruction. The simplest arm knew the phase, pupil, gains and backgrounds. It still produced a 53.5% rim. In [experiment 1](imaged-synthetic/experiment1/README.md), setting the known opaque pixels to their true values brought that down to 18.3%. The intervention uses information unavailable on a general specimen. In [experiment 2](imaged-synthetic/experiment2/README.md) we crossed amplitude parameterization, optimizer and initialization. Direct amplitude with a capped, blurred start reduced the synthetic Adam result to about 20.2%. None of those choices removed the halo everywhere.

On the [first July comparison](imaged-july-comparison/SITREP.md), the original, direct-only, smooth-only and combined starts finished at 67.7%, 70.9%, 62.6% and 66.5% on split 0. An intervention could improve one edge and worsen another. The optimizer and initialization influence the solution. They cannot alone account for the physical data.

A known input x is one solution of y = f(x). A finite-budget nonlinear fit can reach a different solution even in a matched simulator. Weak sensitivity, finite frequency coverage, nuisance variables, parameterization and incomplete convergence are distinct explanations. Finding an imperfect reconstruction does not prove an exact collision between two inputs. A learned mapping g(y) can use its training distribution to choose a plausible inverse. If two admissible objects really produce identical data, a deterministic estimator cannot identify which occurred from those data alone.

## 5. Where in frequency space the rim appears

The [July profiles](imaged-july-comparison/README.md) and [illumination perturbation study](imaged-ring-shift/README.md) examined whether the spacing of the overshoot follows feature width or a frequency shared by many edges. The object field in the narrow July experiment is 896 output pixels wide. The inner illuminations include the strong direct beam. Once the direct beam misses the lens, the camera sees primarily scattered light, and the reference term in the intensity measurement changes. The [local conditioning calculation](imaged-conditioning/README.md) showed an 85% fall in inner-view squared amplitude sensitivity from 38 to 44 cycles per field, with a much smaller change in the outer views. The [reference test](imaged-reference-test/README.md) separates frequency reach, interference and aliasing. See also the [literature notes](imaged-bf-df-literature/README.md). A coincidence of frequency peaks does not identify a unique physical cause.

A [hard-cutoff reconstruction](imaged-july-gibbs/README.md) of an ideal step predicts about 18.7% intensity overshoot. With the chart geometry the predicted rim was about 16.35% at both 200 and 1,000 updates. The fitted July rim grew dramatically over that interval. Finite aperture explains a component and characteristic spacing of the ringing. Its nearly fixed cutoff cannot explain the large late amplification. In the [band intervention](imaged-july-transfer/README.md), damping the suspect frequencies reduced modulation of the finest bars by about 36%. Useful detail occupies the same band. A frequency filter alone cannot distinguish the edge artifact from real stripes.

## 6. Illumination geometry and brightness

An early [radiometric calibration](imaged-july-radiometry/README.md) used coarse chart regions outside the reconstruction to constrain brightness. We rejected this as a general solution because it relies on extra chart knowledge. The [gain audit](imaged-july-gain-audit/README.md) identified near-zero fitted gains under the geometric-mean constraint. Looking at [the source frames](imaged-july-angular/README.md) showed two opposite illuminations whose brightness ordering changed across the field. A single global gain cannot explain that pattern. Effective illumination geometry was suspect. The evidence does not distinguish a metadata error from every other physical source of a direction mismatch.

[Eight model combinations](imaged-july-factorial/README.md) crossed a smooth six-coefficient gain model, alignment and a four-direction finite-source average. Alignment estimates a common tilt and a change in direction across the field from the training crop. It has a physical meaning in the forward model. It is independent of post-hoc image registration. Four splits per combination and 16 additional start-versus-freedom tests separated the effects. At step 200 an informed starting estimate raised correct fine gaps from 3/16 to 16/16 in one matched comparison. Adding the same adjustable variables from zero left the score at 3/16. Shared gains reduced halos in 15/16 paired comparisons. Source averaging helped prediction more consistently than edge brightness.

In the [revised forward fit](imaged-summary/README.md), the relative brightness prediction for two withheld opposite LEDs moved from 0.27 to 6.29 against an observed 5.06. At step 1,000 the rim fell from 71.7% to 40.7%, fine-stripe lateral variation from 0.41 to 0.17 pixels, and held-out error by 31.3%. The improvement on the finest side-lit detail was smaller, 3.9%. A straighter stripe can still be misplaced.

## 7. Learning the inverse directly

The [first CNN](imaged-inverse/README.md) mapped an ordered stack to an object amplitude. The [expanded experiment](imaged-inverse-large/README.md) used 2,048 procedural scenes, 256 from each of eight families, including generic lines and repeated stripe textures. Neither the exact test chart nor the real July captures were training examples. Avoid claiming the network never saw stripes. At 10,000 updates the 115,552-parameter CNN separated all four synthetic gaps with a 5.7% false halo, 21.9% recovered brightness on deliberately planted 18% rims and 0.253 fine intensity RMSE. With the original 80 scenes and 2,000 updates it separated one gap and gave 25.3% and 0.469.

The [frozen July transfer](imaged-july-inverse/README.md) compared a one-pass CNN, CNN initialization plus object optimization and the original solver. On the narrow crop the measured rims were 29.3%, 154.6% and 67.7%. Changing the assumed bar registration changed the gap count. The [wide-field comparison](imaged-july-whole/README.md) contains the full pattern. These crops and the later shift averages have different white references and must be kept separate. In the [network audit](imaged-network-audit/README.md) paired inputs shared identical inner measurements. With only outer measurements varied, the CNN response correlated more strongly with the injected texture than an unrelated one, 0.261 versus 0.006 on average. The outer measurements carry real information into its output.

The [iterative and cold-diffusion pilots](imaged-transformers/methods.md) were eight-step refiners that started from a frozen CNN and included camera-gradient feedback. These are a distinct experiment with different supervision and budget. The record includes the pilot weights, logs and code. They do not answer whether a transformer alone can replace the CNN. We therefore moved to a single forward pass with no CNN or iterative physics feedback.

## 8. Scaling the standalone transformer

[Direct replacement](imaged-direct/README.md) grouped a 2×2 area of 97 captures into 388 readings and projected them to 64 features. Two blocks with eight heads mixed information inside 4×4 token windows. The second shifted its tile grid by two tokens. The [scale test](imaged-scaling/README.md) varied scene count and training updates independently.

| Scenes | Updates | Synthetic fine error | July variation | July stripe strength |
| ---: | ---: | ---: | ---: | ---: |
| 2,048 | 10,000 | 0.344 | 16.2% | 0.127 |
| 2,048 | 40,000 | 0.285 | 18.6% | 0.168 |
| 8,192 | 10,000 | 0.350 | 15.8% | 0.125 |
| 8,192 | 40,000 | 0.280 | 15.8% | 0.131 |

Each AdamW update sees ten random 28×28 crops and compares the central 64×64 output pixels to known amplitudes. The longer schedule also decays the learning rate more slowly. More updates improved the synthetic chart substantially. More training scenes at a fixed step count gave little improvement on that chart. The combined run improved whole-image error on all 64 other scenes relative to the baseline, but shift sensitivity remained.

## 9. Token width and spatial attention

[Full methods](imaged-window/README.md) · [Metrics](imaged-window/overview.csv) · [64 origins](Attention-grid.png) · [Both bar directions](Attention-directions.png) · [Deleted middle stripe](Attention-deleted.png) · [Learning curves](Attention-learning.png)

Every input has 97 fixed LED channels. Each transformer runs once and adds a correction to a fourfold enlargement of the central amplitude. The two 64-wide models project a patch to 64 components. The two 388-wide models preserve the standardized patch as the input residual stream. They expand the model from about 113k to 3.06M parameters. The fifth transformer gives each camera pixel its own 97-component token with a centered 7×7 sliding neighborhood. All five use eight heads and two blocks. They share 2,048 scenes, 10,000 updates and the same crop sequence. The CNN control has six spatial convolution layers.

![Final results by model](Attention-overview.png)

All 64 combinations of shifts from zero through seven camera pixels per axis are undone exactly in output coordinates. Variation is RMS intensity variation over these positions in the two 43×43 finest-bar regions, normalized to unshifted clear white. It is different from the heatmap's change relative to the original alone. The 64 shifts are repeated views of one sample.

| Model | Fine error | Synthetic halo | July variation | July stripe strength | July rim | 64 other scenes, whole / interior amplitude RMSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CNN | 0.253 | 5.7% | 0.0% | 0.400 | 28.6% | 0.0656 / 0.0432 |
| Pixel 97 | 0.283 | 3.3% | 0.0% | 0.090 | 17.9% | 0.0649 / 0.0492 |
| Sliding 64 | 0.284 | 14.2% | 17.4% | 0.266 | 18.8% | 0.0604 / 0.0503 |
| Sliding 388 | 0.382 | 15.1% | 12.9% | 0.098 | 20.8% | 0.0673 / 0.0582 |
| Windowed 64 | 0.344 | 16.1% | 16.2% | 0.127 | 8.9% | 0.0679 / 0.0530 |
| Windowed 388 | 0.433 | 12.5% | 10.5% | 0.050 | 11.2% | 0.0743 / 0.0616 |

The windowed models repeat after an eight-pixel displacement. Sliding 2×2 models repeat after two pixels. The CNN and pixel transformer reproduce the registered crops for every tested integer displacement. This is an architectural property. It does not establish robustness to fractional shifts or moving the physical specimen. Windowed 388 separated all four synthetic gaps at only 7 of 64 positions. The other models did so at all 64. Even a passing gap can be far too dim. The [stripe deletion control](imaged-window/deletion.csv) replaces each true middle stripe separately, regenerates every exposure and measures the changed output.

The pixel model recovered a planted 18% rim at 17.1% while limiting its false halo to 3.3%. Its July vertical and horizontal stripe strengths were only 0.025 and 0.155. The CNN produced 0.297 and 0.502 but also distorted the bars. Stripe magnitude can reward the wrong phase. No July result is a calibrated modulation transfer function. Keeping 388 values increased synthetic error under both layouts. The wider networks also finished with higher training loss. One seed and a common schedule cannot determine the best achievable result for a wider model.

## 10. Initial handoff

The [learned position maps](Attention-positions.png) began with centered preferences and specialized into horizontal, vertical and diagonal offsets. They display the positional term alone. In the proposed [global architecture](imaged-window/global_rope.py), each camera pixel still carries all 97 lights. Fixed rotary encoding of horizontal and vertical coordinates replaces the local bias tables. The two-block model has 197,744 trainable weights, compared with 198,528 in the local pixel model. A small CPU shape and query-chunk equivalence check passed. At that point the global training and M3 comparisons were still pending.

Main open questions remain how far spatial information should travel, whether depth improves the pixel model, and whether the network should compare light directions explicitly. The [next-run guide](MAC.md) lists controls and practical limits. Broad claims about microscope independence or ML novelty need additional real captures, seeds and matched comparisons. The simulator and the ordering of its light channels still encode the nominal acquisition.

## 11. Continuation

See the [coordinate and illumination studies](imaged-turn/SESSION.md), [sign experiment](imaged-quad/RESULTS.md), [frozen decoder study](imaged-probe/RESULTS.md) and [Mac global attention report](mac-report/attention-range.html). The [latest handoff](CONTINUE.md) puts the two branches of the research together.
