# From predicting captures to testing reconstructed detail

**Research question** — Can a learned inverse recover fine structure across different microscopes, and can we show that the measurements support the detail it predicts?

The [essay](https://www.rspcunningham.com/imaging-is-learning) framed microscopy as optimizing an image and a differentiable camera model together. We started with a publication question and ended up with a way of testing what the inverse actually learns. The [early notebook](../SESSION.md), [publication plan](../imaged-paper-plan.md) and [prior art](../imaged-prior-art.md) cover the starting point. Holding out views already has precedent. The scientific opportunity is to test where that validation succeeds and where it misses a wrong reconstruction.

## What we ran

| Question | Intervention | What we learned |
| --- | --- | --- |
| Does the model predict new camera images? | [Withhold entire lights](../imaged-no-ring3/README.md), exclude faulty ring 3 and compare background models. | Four splits used 97 views for reconstruction and 32 for testing. Per-light offsets cut calibrated error 2.17% versus per-ring offsets. Five captures accounted for roughly 47% of the original matched gap. Calibration used separate pixels from held-out captures. |
| Does lower loss mean a more faithful object? | [Continue from 200 to 1,000 updates](../imaged-stopping/README.md). | Held-out error improved 0.92%, while the mean white halo grew from 28.4% to 71.7%. |
| Can we just erase the halo? | [Remove or regularize the fitted rim](../imaged-halos/README.md). | Removing the excess increased held-out edge error 8.3%. Regularization reduced it but introduced a dip. The fitted model relied on some of that excess. |
| Is the simulator wrong? | [Generate noiseless images and invert with the exact same model](../imaged-synthetic/protocol.md). | Even with camera and phase known, one fit developed a 53.5% rim. Parameterization and initialization changed the optimizer’s result. This alone cannot distinguish weak constraints from incomplete convergence. |
| Is it ordinary ringing? | Compare [ideal frequency cutoff](../imaged-july-gibbs/README.md), [frequency removal](../imaged-july-transfer/README.md) and [bright versus dark measurements](../imaged-conditioning/README.md). | A hard cutoff predicted roughly 16% on this chart, almost unchanged with training. Damping the band weakened the finest stripes by 36%. Some useful signal occupies the same band as the halo. |
| Which camera freedoms matter? | Audit [raw data and gain collapse](../imaged-july-angular/README.md), then vary alignment, shared gains and light-source extent. | The [revised fit](../imaged-summary/README.md) reduced late halo from 71.7% to 40.7% and fine-stripe lateral variation from 0.41 to 0.17 pixels. Effective geometry appeared wrong. The evidence did not isolate errors in the recorded coordinates. |
| Can a network learn an inverse? | [Train a CNN on 2,048 synthetic objects](../imaged-inverse-large/README.md), then [transfer to July](../imaged-july-whole/README.md). | The CNN separated all four synthetic gaps with 5.7% false halo. Generic stripes appeared in training. The chart and July did not. Subsequent object optimization could reintroduce severe ringing. |
| What should a spatial token represent? | Try [CNN-based iterative and cold diffusion pilots](../imaged-transformers/methods.md), then [standalone transformers](../imaged-window/README.md). | More updates helped the first windowed model far more than more scenes. A token per pixel with sliding attention removed sensitivity to tested integer shifts. Width alone did not help. See the [subsequent Mac study](../mac-report/attention-range.html) for global 2D RoPE. |
| Can we vary the microscope? | [Encode each reading with its coordinates](../imaged-continuous/RESULTS.md), [pool 1×1 versus 3×3 capture features](../imaged-local-views/RESULTS.md), and [alternate attention over lights and space](../imaged-direction/RESULTS.md). | Coordinate-aware models transferred better to unusual layouts. Randomizing angles at fixed radii barely changed many scores. The 1×1 model was a useful baseline on actual stripe changes. |
| Does direction matter when the images are identical? | Construct [matched pairs](../imaged-direction/RESULTS.md) and [add difference loss](../imaged-mixed/RESULTS.md). | A small classifier could identify the correct candidate. The ordinary reconstructors struggled. The difference-trained 1×1 model recovered 94.18% at 0° and 0.008% at 45°. A sign-only change in coordinates exposed its weakness. |
| Is the training set missing fine detail? | [Cross three light distributions with two object distributions](../imaged-six/RESULTS.md). | On all 24 ring setups every enriched version lowered finest-bar error. The ring version went from 41% to 77% recovery in the stripe-deletion test. July halo rose from 11.5% to 22.2%. The disk version won on unseen disks and spirals. |
| Can the model learn direction at arbitrary angles? | [Start from disk + fine, rotate the pairs, change the layout and isolate difference loss](RESULTS.md). | This experiment uses matched training runs, new random orientations and the same held-out chart and July tests. |

The percentages above belong to different protocols. Absolute halos use different fields of view and white references in some studies. Comparisons within each row are the relevant ones. July is a repeatedly inspected development case with no exact high-resolution target.

## Three tests that answer different questions

1. **Hold out a camera view.** Does the reconstructed object predict unseen measurements? A plausible camera fit can still contain spurious edges.
2. **Erase a stripe and simulate again.** Does a change in the scene produce a change at the right place? Compare the entire difference patch as well as the stripe centre.
3. **Keep every measured pixel fixed and change its light assignment.** Does the model use the precise direction when that is the only clue to the right answer? Test novel orientations to expose shortcuts.

## Ideas still open

- Use a differentiable microscope simulator to supervise the object through masked real captures. Predict two held-out views and also penalize errors in their difference. Prevent the masked views from influencing input normalization, calibration or the centre shortcut. This gives a direct training gradient.
- [Query a model by light direction, aperture and output sampling](../imaged-mixed/PROPOSAL.md). Compare decoding a requested image directly with rendering all queries from a single predicted object. An on-axis larger aperture is a useful high-resolution query. Its physical output is still a camera image.
- Learn how to combine signed light direction with spatial direction. Test both the angle dependence and the fidelity of unrelated targets. A high score on curated pairs alone is insufficient.
- Acquire a genuinely new physical test field and repeat the best controls under several training seeds before making broad claims about instrument independence.
