# Are the direct models overfitting?

This diagnostic evaluates the previously trained CNN and standalone transformer. No updates were made. All measurements were generated from synthetic scenes with the original 97-view simulator, with ring 3 excluded. The July images and test chart are absent.

Run compare_seen.py with the original CPU PyTorch environment, then output.py with Python, pandas, NumPy and matplotlib. The scripts use the sibling imaged-direct, imaged-inverse-large, imaged-inverse-demo, imaged-july-factorial and imaged-synthetic directories in this workspace.

The training sampler was replayed from seed 1846 and both archived draw counts were checked. A fixed random sample of 24 training scenes per family was drawn across all eight families. The amplitude and phase hashes of the regenerated training scenes were verified against the original manifest. A new scene from the same family was paired with each sampled scene. Each pair shares the exact crop coordinates used during training. The 192 new scenes use generator indices 880000 to 880191. All scene pairs, including repeated crops from each scene, stay together in 10,000 bootstrap resamples stratified by family.

The comparison reproduces the training inputs and half-precision cache and measures raw predicted amplitude error in the central 64 by 64 output pixels. Each scene_errors.csv row reports the number of crops and the sum of their individual mean squared errors. The plotted RMSE is the square root after pooling over crops. The early set uses only crops drawn during the first 2,000 updates so all five saved checkpoints have trained on those examples. The final set includes all draws from the sampled scenes throughout the run.

The difference called extra_gap is the transformer minus CNN difference on fresh examples less the same difference on training examples. This estimates the extra disadvantage on new scenes. A small difference is evidence against a large memorization gap within the simulation distribution. The experiment changes neither training data size nor compute, so it cannot measure the effect of increasing either.
