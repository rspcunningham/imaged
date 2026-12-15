# Randomly oriented training pairs for the 1×1 reconstruction network

[Results](RESULTS.md) · [Input design](bank.py) · [Training](fit_turn.py) · [Measurements](evaluate.py) · [Extra tests](transfer.py)

## Question and controls

Can a network learn the dependence on illumination direction without giving up accuracy on real images and on unrelated synthetic targets? All models start with the disk + fine checkpoint from the six-distribution study. It was trained from scratch for 6,144 updates on 1,024 synthetic scenes. All models use its identical 104,984-parameter continuous-coordinate architecture. It embeds each reading pointwise, pools 97 illuminations at each location, then applies two spatial attention layers and predicts a residual above an enlarged centre capture. Ring 3 remains excluded.

| Code | Ordinary scenes per update | Other examples per update | Difference weight |
| --- | ---: | --- | ---: |
| F | — | Original checkpoint, no continuation | — |
| O | 8 | None | 0 |
| P | 4 | 2 symmetric pairs at the original orientation | 0 |
| L | 4 | Same as P | 4 |
| R | 4 | 2 symmetric pairs at random orientations | 0 |
| T | 4 | Same as R | 4 |
| U | 4 | 2 disk pairs at random orientations | 0 |
| V | 4 | Same as U | 4 |

The seven continuations start new AdamW optimizers at 0.00085 with cosine decay to 0.00008 over exactly 2,048 updates. Weight decay is 0.0001 and the gradient norm limit is 0.15. The training schedule matches the earlier mixed-pair experiment. All have the same number of examples and updates. O sees twice as many ordinary crops. There is one common starting checkpoint and one matched run per condition. The last update is always used. Validation on 24 other objects during training serves only to show progress.

The first four examples of every update match across all seven runs. Ordinary scenes use 1,024 fresh base images numbered 1024 through 2047, with the added fine features from the disk + fine generator. Each uses a central exposure plus 96 positions drawn uniformly in area over a disk, with randomized camera settings. A batch uses 18×18 readings per view. The central 24×24 region of the 4× output contributes to the objective, following the paired training protocol. No resolution chart, July image or validation example is used in the loss. The ordinary scene generator includes repeated stripes, individual strokes, textures, dots and curves.

## Pair construction

Each pair contains two different synthetic objects with the same coarse structure and different fine gratings. Selected light positions change between the two objects such that the entire measured stack remains identical. A model sees each member separately. Access to the correct light direction is required to tell them apart. The analytical camera uses ideal circular support and integrated detector pixels. The ordinary simulator uses softer edges and varying aberrations. This distinction limits the interpretation of transfer.

The 4,096 underlying paired examples use seeds 0 through 4095. Fixed means no additional rotation. Light positions, camera parameters and object frequencies still vary. For R, T, U and V, each pair receives an independent uniform rotation over a full turn, shared across all four runs. The two objects and lights are rotated analytically before rendering. The sensor grid stays fixed. There is no image interpolation.

* In P, L, R and T, both members have exactly the same symmetric set of 97 coordinates. Some light assignments differ by reflection.
* U and V receive the same two targets at the same orientation as R and T. A new centre-plus-96 disk layout is sampled up to 2.2 times the objective cutoff. We retain draws for which the required frequencies remain visible and the two candidates do not interfere with unrelated components. For the second object we reflect just the affected light directions. Per-reading radii match but the coordinate sets can differ. The paired positions are conditional on visibility and matching, so these are more constrained than the ordinary disk draws. The exact paired background also follows the analytical camera's radial bands.

All pairs are checked by independently simulating both image stacks. Every pixel must match exactly. The implementation also checks radial equality, target identity between rotated families and input hashes within each comparison. Each example is processed independently, with no pair identifier or partner embedding given to the network.

## Loss

For amplitude errors e and mean squared pixel value M, each update minimizes

    [sum of M(e) over all eight images + λ × sum of M(eA − eB) over two pairs] / 8

λ is 0 or 4. This keeps every ordinary reconstruction term active. An automatic test compares the loss and its gradient to the expanded expression. O uses just the average over the eight ordinary images.

## Evaluation

- **Original pairs** use 128 held-out seeds 100000–100127 from the preceding studies at 0°, 22.5°, 45° and 90°. Each angle reuses the same underlying objects. New layouts can reuse component frequencies from training, especially at 0°. At 45° only the coordinate signs change between paired inputs. The target difference is the same size as at 0° up to cropping effects.
- **Analytical control** uses the same 45° images and coordinates plus the two candidate frequencies, reference frequencies, pupil cutoff and per-light background. It estimates amplitude and phase by fitting sinusoidal components. This check has more prior information than the networks. It verifies that the test is solvable with a calibrated model. See [implementation](control.py) and [per-pair errors](results/control45.csv).
- **Angle sweep** adds 13 angular settings for the three difference-trained models, using the same 128 objects. This secondary test was chosen after the first validation check. It maps how quickly the response changes around 45°. Pointwise intervals share underlying examples across angles.
- **Fresh pairs** use 128 additional seeds 320000–320127. Each receives its own continuous random angle. We render the very same targets with symmetric and disk layouts. For a control, independently randomize x and y signs for each light while keeping its radius and pixel data fixed. Use the same random signs for both members. These altered coordinates can be inconsistent with the images. The change in score measures sensitivity to signed directions on this task.
- **Scores** use independent 24×24 sensor crops with central 48×48 amplitude targets for pairs. Let D be the true object difference and R the reconstructed difference. Recovered change is the sum of inner products of R and D divided by the summed squared norm of D. A value of 100% is the correct projected size. It can exceed 100% and can coexist with errors in other directions. Difference error reduction is one minus the summed squared error of R relative to D divided by the summed squared norm of D. It penalizes spurious changes. Both scores are zero for identical predictions. Individual accuracy asks whether each output is closer to its own target than to the other one, counting ties as half.
- **Full charts** use 24 held-out ring setups including 12 rotated light layouts, 12 random-angle layouts, 12 random disks, 8 spirals and the nominal case. The 12 angle and disk cases reuse the first 12 ring cases' objective settings. Figures show the first setup in each family. Tables aggregate all setups in a family. Error is normalized intensity RMSE on the two finest triplets. The gap score counts separable gaps out of four. The bar direction diagnostic permutes azimuths while retaining each radius.
- **Stripe deletion** removes the middle black stripe of a finest triplet, then simulates all 97 views again. The desired intensity increase in the erased stripe is 100% of white. The full change-patch error includes unintended changes around the stripe. Both orientations are evaluated independently.
- **Real transfer** uses the same frozen networks on 97 July green captures and nominal coordinates without fitting. The halo is average peak excess brightness at three plain edges relative to a white reference. The finest-bar contrast uses the first harmonic under two existing chart registrations. No exact high-resolution reference exists. A stronger periodic signal can be displaced or spurious. Another 32 ordinary synthetic images assess generalization off the chart.
- **Uncertainty** uses 5,000 paired bootstrap draws of complete underlying objects or camera setups, conditional on these weights. No training-seed uncertainty is estimated. The same chart and July field have been examined in prior investigations. Cross-model comparisons on those images are exploratory.

## Reproduction

Extract the archive inside the experiments directory of imaged on the experimental branch at commit 0b55d50efe77dc9305859765542d88b9f54865b3. The imaged-turn directory needs the adjacent imaged-window, imaged-july-whole, imaged-july-factorial, imaged-synthetic and imaged-inverse-demo directories. The archive includes the F weights and supporting files from the earlier direction and six-way studies. Use Linux with Python dependencies from ../imaged-window/requirements.txt. The original host used four CPU cores, g++ with OpenMP and a 16 GiB memory limit.

    cd imaged-turn
    sha256sum -c SHA256SUMS
    export TP=python
    bash build.sh
    bash replay.sh

The optional Node 20+ check emulates viewer interactions offline. Without a compiler, export NATIVE_TORCH=1 and skip the build step for a slower run. EVAL_THREADS controls test concurrency. For a fresh training run, use bash start.sh instead of bash replay.sh in a new copy. It overwrites model outputs in that copy. Floating point and CPU implementations can change training trajectories. The original monitor log is included. To regenerate the progress data, run monitor.py with the intermediate checkpoints available after training.

Metrics come from full-precision outputs before figure rendering. Large preview arrays use half precision, and the self-contained HTML uses quantized amplitudes. Replay rebuilds these intermediate arrays and the viewer. The tables in results include individual measurements, training logs and paired effects. The static report can be regenerated with python notes.py.
