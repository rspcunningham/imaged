# Continue here · global attention and illumination coordinates

Read this first in a new session on `experimental`. The cloud work and Mac work share base commit `0b55d50efe77dc9305859765542d88b9f54865b3`. The library and the original essay are in the repository root. The experiments are self-contained research records to the extent described below.

[Mac experiment report](mac-report/attention-range.html) · [Cloud pooling tests](imaged-probe/RESULTS.md) · [Earlier notebook](SESSION.md) · [Study index](INDEX.md) · [Figure catalogue](FIGURES.md)

## Current direction

The goal is one learned inverse that recovers fine structure supported by the measurements, avoids inventing edge halos and works across microscopes drawn from a distribution. Provide structure such as spatial and illumination coordinates. Avoid fitting against known chart geometry or assuming a precisely calibrated microscope. July is a development example with no independent high-resolution reference. Exclude ring 3. Retain the 97 green captures and distinguish sensor pixels from object pixels at 4× sampling.

The [queryable representation proposal](imaged-mixed/PROPOSAL.md) records the separate idea of predicting held-out views and conditioning requests on illumination and aperture. No query network has been trained here.

The latest priority is **scaling global spatial attention**. No new training was requested during the handoff. The Mac report is the source for the local experiments. Its 13 figures are embedded in the HTML. Open it in a browser. This cloud snapshot includes the report as supplied. Mac-only edits, logs and checkpoints need to be reconciled with the Mac checkout. Check the branch history, local changes and existing results before launching anything.

## What happened on the Mac

The original [global pixel model](imaged-window/global_rope.py) uses one token per sensor location. It packs the 97 ordered measurements into that token, applies two unrestricted spatial attention blocks with 2D rotary position encoding, then predicts a 4×4 correction to the centre exposure. A 28-pixel training crop exposed a large-field failure. Moving a single rotary period shifted a second-block attention peak from 138 to 163 pixels. Restricting the second block of the mixed-size continuation to ±27 pixels at inference reduced full-field MSE by 60.5%. Its first block remained global.

The later comparison trained five models from scratch on the same sequence of 16, 32 and 64 pixel inputs, batch size one, 10,000 updates, supervising all pixels. Optical RoPE used periods of about 10.29, 28 and 1,024 camera pixels. At 64 pixels it improved held-out amplitude MSE by 12.5% over original RoPE across eight scenes. Optical RoPE still had 23.4% higher MSE than the CNN. Optical RoPE recovered a real 18% synthetic rim as 17.8%, while the CNN overshot to 28.3%. Their finest-bar intensity RMSEs were 0.432 and 0.315. One training seed limits conclusions.

In the optical model, 1.79% and 65.21% of attention fell within 7×7 in blocks one and two. A broader first block could help infer acquisition conditions. The attention maps alone cannot establish this. Going from 32 to 64 improved the former borders by 2.57% while interior MSE increased 0.63%. For the three rounded periods, mean cosine similarity to zero offset is 0.931 at one pixel, 0.915 at 30 pixels and 0.920 at 31 pixels. Those are untrained positional similarities. Test sensitivity to suspected repeats by intervention.

## What happened in the cloud

The cloud studies change how the light readings are combined at each sensor location. The Mac runs test how information moves across spatial locations. Keep those two design choices separate.

| Study | Main finding |
| --- | --- |
| [Tokenization review](Imaged-tokenization-review.pdf) and [layout diagram](Imaged-token-layouts.png) | Background on representing angles, pixels and combinations of the two. Includes a [Zhao architecture diagram](Imaged-Zhao-architecture.png). |
| [Continuous coordinates](imaged-continuous/RESULTS.md) | The fixed-channel CNN was strong on familiar rings. Continuous illumination encoders handled unfamiliar spiral layouts better. |
| [Per-light 1×1 and 3×3 features](imaged-local-views/RESULTS.md) | Looking at neighbours before pooling helped some edge scores. The pointwise control better preserved the finest stripe. |
| [Alternating attention and paired objects](imaged-direction/RESULTS.md) | Two different objects can have identical stacks of measured images with different light assignments. The paired test isolates use of direction. |
| [Mixed paired training](imaged-mixed/RESULTS.md) and [sampling audit](imaged-sampling-audit/layouts.png) | The additional difference loss improved some pair scores but failed at 45° and compromised fine-bar accuracy. |
| [Six training distributions](imaged-six/RESULTS.md) | Adding fine features helped on every held-out ring setup. Checkpoint F uses random disk layouts and fine features. Training includes generic stripes, never the test chart. |
| [Continuously rotated pairs](imaged-turn/RESULTS.md) | T recovered 97.48% of the true change at 0° and 0.071% at 45°. At 45° a sign change is the sole distinguishing coordinate information. |
| [Quadratic coordinates](imaged-quad/RESULTS.md) | Adding x² − y² and 2xy to the existing scaled coordinate features raised 45° projected recovery to 0.304% on the previous 128 pairs. Q uses the sign, but the response is tiny. |
| [Frozen pooling probes](imaged-probe/RESULTS.md) | The 64 pooled channels retain enough information for a supervised CNN decoder. On 256 fresh 45° pairs, Q reduced difference error by 0.47%, a new decoder by 79.63% and whitening plus that decoder by 95.45%. On a changed disk layout the whitened score fell to 60.0%. Adding a direction-weighted sum raised it to 70.8%. |

![Same camera pixels with two different lighting assignments](imaged-probe/results/Patterns.png)

The probes trained on an analytical family. They are diagnostic decoders. No transfer to July or the chart has been established for them. Percentage recovery measures the amplitude of the correct change. Difference error reduction penalizes incorrect changes as well. Avoid mixing these scores or treating the probes as an ablation of whitening in the original model.

## Proposed next comparisons

1. Use the latest Mac implementation and reproduce its two-block optical RoPE conditions. Check whether the Mac branch has already continued beyond the supplied report. The 128-pixel pilot stopped at 1,300 updates. Keep it distinct from the finished 64-pixel study.
2. Compare two blocks (197,744 parameters) and four (393,726) at the 64-pixel cap, with full global attention. Hold the width, crop sequence, optimizer, seed, exposure order, loss and evaluation targets constant. Record time and compute. Then study width, head dimensions and position frequencies separately.
3. Isolate attention range with a matched control. Measure interior and border errors on the same pixels. Check 30–31 pixel offsets against a matched number of other offsets. A 64-pixel input cannot establish whether the old 138-pixel repeat is gone.
4. For eventual variable microscopes, pair the continuous-coordinate encoder with the global spatial transformer. Test channel whitening and the extra direction-weighted sum independently under ordinary training. Include the rotated pairs, stripe deletion, planted rims, plain edges, fine-bar accuracy, crop shifts, unseen setups and frozen July transfer. Use multiple seeds and new physical acquisitions before making broad claims.

## Files and replay

- The [original Mac guide](MAC.md) documents setup and the initial 28-pixel run. Its original launch command does not reproduce the later five-way Mac experiment.
- The new cloud study directories sit side by side under `experiments/`. The supplementary ZIP instructions in individual reports describe standalone deliveries. In this checkout the shared dependencies are already present. For the Linux CPU replay, use the [requirements](imaged-window/requirements.txt), set `TP` to a Python interpreter with PyTorch and build `imaged-direction/local.so` by running `bash build.sh` from `experiments/imaged-direction`. The native PyTorch fallback uses `NATIVE_TORCH=1`. The archived custom kernel and multiprocessing runs target Linux. The MPS implementation is separate.
- For the pooling comparison, run `bash replay.sh` inside `imaged-probe` in a disposable copy. It trains the probes again and writes new results. The original Q and F checkpoints are already in the checkout. The [summary](imaged-probe/results/summary.csv), [seed scores](imaged-probe/results/individual.csv) and [paired effects](imaged-probe/results/effects.csv) can be read directly.
- The [file manifest](continuation-files.csv) covers the new studies, their archived inputs and figures, the review and Mac report. Generated training caches, compiled objects, process markers, duplicate delivery ZIPs and raw datasets stay outside Git. The [earlier archive scope](README.md#archive-scope) still applies to the earlier work.
