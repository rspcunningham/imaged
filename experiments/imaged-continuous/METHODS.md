# One inverse model across microscope configurations

This folder accompanies the experimental branch of [ImAGeD at 0b55d50](https://github.com/rspcunningham/imaged/tree/0b55d50efe77dc9305859765542d88b9f54865b3/experiments). It holds three trained models, a comparison against the earlier frozen CNN and pixel transformer, and the test protocol. The task is to reconstruct amplitude at 4× sampling from intensity measurements and estimated illumination coordinates. This is a test of transfer within a limited family of microscopes. Each input includes a centre exposure.

## What varied

The 2,048 synthetic training objects are the same as in the earlier comparison. Hashes of the generated amplitude and phase are checked against the archived table. The eight families contain textures, sharp lines, shapes, phase variation and repeated stripes. Neither the target chart nor the July images were included. One instrument was drawn per training scene, plus different subsets of exposures on the fly.

The renderer uses the earlier Fourier simulation and detector pixel averaging. At the nominal settings it reproduces the chart captures to within 4e-7 intensity. All coordinates below are cycles per camera pixel. The optical changes are expressed in those effective units, so changing the wavelength, lens or geometry is meaningful only insofar as it changes the frequency shift or pupil.

- Scale the original illumination coordinates by a factor between 0.89 and 1.12. Rotate the entire layout uniformly. Vary each ring’s scale by up to 3.5% and angular offset by up to 0.05 radians. Add per-light angular jitter with SD 0.035 radians and bounded radial jitter of 0.5–5.5% depending on the setup.
- Draw the objective cutoff between 0.103 and 0.136. The nominal value is about 0.1185. Use a smooth aperture with a 0.5 Fourier-bin edge. Add defocus and two astigmatism components with respective coefficients in ±0.32, ±0.16 and ±0.16 radians. The network receives no pupil parameters. See optics.py for the exact polynomials and distributions.
- Keep the original 4× output grid, noiseless image formation, unit gains and simulated backgrounds by nominal slot. These backgrounds are 0.03 for central and inner illuminations, then 0.004, 0.002 and 0.0013. The layouts exclude the original ring 3 throughout. There is no simulation of read noise, drift or finite light sources.
- The generated synthetic measurements use the actual illumination coordinates as metadata. The real measurements use the nominal coordinates without correcting alignment or refitting the instrument. The nominal field and acquisition order were checked against the archived data.

## Architectures

Let s = sqrt(max(I,0) + 0.01). The new networks share a smooth radial standardization approximating ranges from the earlier simulation bank. They do not estimate statistics from the July stack. They map (kx,ky,radius) and four bands of sine and cosine features to a learned 64-dimensional coordinate representation. Each encoder pools over a variable number of readings at each location using the same function at every location. All include the mean coordinate features for coverage and a feature from the light closest to the origin. See sets.py for normalization constants. Each model gets its own independently trained copy of the shared architecture.

| Encoder | Pooling | Trainable parameters |
| --- | --- | ---: |
| Linear | Sum of standardized readings times a direction learned from the coordinates | 99,224 |
| Nonlinear | Linear contribution plus a second learned direction scaled by a coordinate-conditioned SiLU of each reading | 103,514 |
| Attention | Four learned queries. Softmax over captures varies by pixel. Keys depend on the coordinates and reading. Each query pools 16 value features. | 100,296 |

The decoder has one 64-wide token per camera pixel, two 5×5 sliding self-attention blocks with four heads and learned relative spatial biases, then a linear 4×4 output per pixel. It predicts an additive correction to the enlarged central amplitude. The old pixel transformer is the 198,528-parameter 7×7 sliding model. The CNN has 115,552 parameters. Both older models use a fixed ordered stack. The five output amplitudes are clipped to [0,1] and squared for intensity analysis.

The linear encoder is linear in standardized readings conditional on k. It includes the common coverage and central branches. The new attention model does one stage of pooling before spatial attention. This experiment does not evaluate dense 3D attention or repeated alternation of the two axes.

## Training and comparisons

The new networks share initialization of common layers, sampling order and optimizer settings. Each update uses the same random crop batch for all three. A batch keeps 49, 65, 81 or 97 exposures with probabilities 0.2, 0.2, 0.2 and 0.4 respectively. The centre is retained. The remaining indices are sampled without replacement. The final weights after 10,000 updates were fixed in advance. AdamW uses a cosine schedule from 0.0018 to 0.00012 with gradient norm clipping at 0.15 and weight decay 0.0001. The loss is MSE against the original synthetic amplitude in the crop interior.

The CPU run used four 20×20 crops per update and scored the central 48×48 object pixels. The older models trained for 10,000 updates with ten 28×28 crops and 64×64 scored pixels. Thus the new training exposure is 40,000 crops per model versus 100,000 for the baselines. The new models also have smaller spatial context. This comparison measures the performance of the five fitted predictors. It does not isolate the causal effect of the encoder versus training distribution or budget.

## Evaluation

- **24 held-out microscopes** image the same synthetic test chart. The first 12 retain original angular ordering with perturbed positions and changed optics. The next 12 include full rotations, with a cyclic shift per ring chosen to minimize the sum of squared distances to the nominal coordinates. This gives the fixed-channel models a fair slot ordering. All five receive the same 97 exposures. The two illustrated examples are the first draw in each group, selected before scoring.
- **Eight spiral layouts** replace the rings by 97 points on a golden-angle spiral. The radial extent is drawn between 0.225 and 0.27. The centre is fixed and the other points are assigned to baseline slots by minimum squared coordinate distance. These cases lie outside the training layout family and are reported separately.
- **Coordinate controls** keep all image data fixed while supplying either the old nominal coordinates or angles shuffled within each ring at fixed radius. Subset tests use the same nested 49 and 73 captures per setup across the new models. There were no 73-capture training inputs. Scores on these tests use the 24 held-out ring setups.
- **Deletion controls** remove the centre stripe from one orientation of group 9.3, preserve phase and simulate all 97 exposures again. The ideal intensity change is from zero to one unit of clear white. Both orientations are evaluated for each of 24 setups. The post-deletion readout uses a crop with margin exceeding each network’s context.
- **Other scenes** test 32 independent generated objects, four from each family, paired with 32 more unseen rotated setups. Their hashes are checked against the training scenes. The interior amplitude RMSE excludes 24 output pixels on every side.
- **July** uses the same 360×360 green measurements in split 0 as the prior wide comparison. 97 exposures enter inference, the 32 withheld views are excluded. All measurements from ring 3 are excluded. One pass per model, with no fitting, ensembling, shift averaging or chart-dependent modification. July has no known high-resolution target. Real results are descriptive.

The chart’s finest-bar error is the mean of the two intensity RMSEs measured on fixed 43×43 group 9.3 patches. The plain-edge rim averages 12 exterior peaks relative to white. Two other squares carry genuine 18% rims, scored separately. For July, the rim is the mean excess peak across three fixed strips and stripe strength is the mean magnitude of the first harmonic for two group 9.3 orientations. It can reward distortions or misplaced stripes. Both previous July registrations are in july.csv. The figures use the bright-field registration. All July displays use the same white region per method, sensor x=504…548 and y=410…425. The panel limits are 1.3 times white on July and 1.7 on the simulations.

All scores use floating-point predictions. The interactive display stores 8-bit amplitude up to twice clear amplitude. The separate full-resolution PNG figures are rendered from the original float outputs. Paired intervals in paired.csv use 5,000 bootstrap resamples of 24 setup rows. They describe this sample of instruments on one chart, conditional on one set of trained weights. The training seed was 481903. No interval estimates model initialization uncertainty or variability across physical specimens.

## Replay

Extract this directory under experiments/ in the linked revision. It uses sibling directories from that checkout. See ../imaged-window/requirements.txt. Linux with a C++ compiler and OpenMP was used here. Set TP to a Python with CPU PyTorch, numpy and the simulator dependencies. The command python should have scipy, pandas and matplotlib. They may use the same environment. Node 20+ runs the optional viewer test.

~~~sh
export TP=python
bash build.sh
python spirals.py
bash final.sh
~~~

This regenerates the scores and figures under out/ and the offline viewer. A portable CPU alternative is to set NATIVE_TORCH=1 and omit build.sh. The sliding implementation is checked against direct PyTorch for outputs and gradients. The two existing baseline outputs are checked against the saved July and nominal synthetic predictions. The weights are hashed before and after evaluation. Whole-pixel shift and joint image–coordinate permutation checks on the new models are in invariance.csv.

To retrain from scratch, use a fresh copy of this folder and allow about 16 GiB RAM. The simulator uses a 9.6 GB anonymous shared-memory cache and Linux fork. In this folder run the following after building the attention routine.

~~~sh
source env.sh
echo '10000 4 20 4 fresh' >go
"$TP" -u bank.py >training.log 2>&1 &
pid=$!
while [ ! -s fresh/counts.csv ] && kill -0 "$pid" 2>/dev/null; do sleep 5; done
touch done
wait "$pid"
~~~

The weights are written to fresh/ while final.sh reads fit/ by default. The supplied replay files keep original model weights. A fresh training run can have small numerical differences.
