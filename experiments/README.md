# Imaging is learning — experimental record

**[Start here for the latest cloud and Mac handoff](CONTINUE.md)** · [Mac report](mac-report/attention-range.html) · [Pooling results](imaged-probe/RESULTS.md)

[Session notebook](SESSION.md) · [Mac setup and next run](MAC.md) · [All figures](FIGURES.md) · [All experiment folders](INDEX.md) · [Measurements](imaged-window/overview.csv)

The question that connects these experiments is whether we can tell **detail supported by the measurements** from **detail introduced by the reconstruction**. In particular, can we recover the thinnest bars without inventing white borders around dark features?

![Matched one-pass comparison](Attention-overview.png)

### Start here

- [July full chart](Attention-July-all-full.png) and [synthetic full chart](Attention-synthetic-all-full.png) include the original optimizer, CNN, five local transformers and the reference.
- [Translation test](Attention-grid.png) and [actual July crops](Attention-July-shifts.png) show which changes come from where the algorithm places its grid. Open [the interactive chart viewer](Attention-viewer.html) locally for arbitrary shifts, zoom and highlight controls. GitHub displays the HTML source.
- [Pixel tokens](Attention-tokens.png), [attention neighborhoods](Attention-neighborhoods.png) and [learned offsets](Attention-positions.png) explain the architectures.
- [Forward-model findings](imaged-summary/README.md) and [learned reconstruction methods](imaged-window/README.md) explain the two routes we explored.
- [Global pixel transformer](imaged-window/global_rope.py) and [training entry point](imaged-window/train_global.py) document the initial setup. The [Mac study](mac-report/attention-range.html) reports training results and a later comparison of five models.

### Main findings

1. Predicting withheld pictures is useful, but a lower prediction error alone cannot establish accurate edges. A halo grew from 28% to 72% while that error improved by less than 1%.
2. Joint illumination and gain estimation improved the July fit. A matched simulation still produced ringing with correct optics. The evidence points to several contributors.
3. The CNN achieved the lowest synthetic error on the finest bars. The per-pixel transformer produced the smallest synthetic halo. Both were stable over integer shifts. The pixel transformer had weak vertical-bar contrast on the real chart.
4. At equal training steps, retaining all 388 patch values increased bar error in both attention layouts. Matching the step budget leaves each architecture's best possible training recipe open.

All results are exploratory. The repeated grid positions and illumination splits share a physical chart. The main learned comparison uses one seed. The real chart has no independently measured high-resolution reference. Do not interpret stripe contrast as calibrated resolution.

### Archive scope

The branch starts from imaged commit `683f0ef2e269ab252b74e49aa83eedc7a52e2dfd`. The library and original essay figures remain in place. This folder preserves the research scripts, records, training histories, fitted network checkpoints, figure assets and offline viewers. It also includes the processed evaluation fields and frozen arrays used by the final comparison. The original acquisition archive stays with [imaged-data](https://huggingface.co/datasets/rspcunningham/imaged-data).

Large intermediate reconstructions, raw capture directories, optimizer resumes, generated training banks, compiled libraries and duplicate ZIP deliveries are outside the branch. [Inventory of excluded workspace arrays, state and archives](excluded.csv) gives original filenames, lengths and SHA-256 digests. Some early scripts expect the original Linux directory layout and separate caches. Their saved scores and figures remain inspectable, and their original reproduction notes document the corresponding experiment. The historical notes may mention a standalone ZIP or a generated file that is absent from Git. [The Mac guide](MAC.md) supersedes those notes for the initial Mac setup. See [the continuation](CONTINUE.md) for later studies.
