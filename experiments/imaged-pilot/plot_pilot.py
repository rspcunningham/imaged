"""Plot the pilot from the complex objects and scores.csv using Matplotlib."""
from pathlib import Path
import argparse
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=Path('results/july_background_pilot'))
    args = parser.parse_args()
    folder = args.input
    with (folder / 'scores.csv').open() as f:
        rows = {v['mode']: v for v in csv.DictReader(f)}
    names = [('zero', 'No offset'), ('frozen', 'Fixed initialization'),
             ('ring', 'Learned per ring'), ('learned', 'Learned per LED')]
    fig = plt.figure(figsize=(12.8, 8.6), dpi=165, facecolor='#fbfbf9')
    ink, muted, accent = '#142b3d', '#415a69', '#006857'
    fig.text(0.047, 0.93, 'Where does the texture go?', size=23, weight='bold', color=ink)
    fig.text(0.048, 0.882, 'USAF target   /   28 July 2026   /   One 224 × 224 crop   /   145 LEDs   /   200 steps per fit',
             size=12.4, color=muted)
    fig.add_artist(plt.Line2D((0.048, 0.952), (0.85, 0.85), color='#bbc6c7', lw=0.7))
    for index, (mode, label) in enumerate(names):
        x = 0.048 + index * 0.231
        fig.text(x, 0.802, label, fontsize=13, color=ink, weight='bold')
        image = np.abs(np.load(folder / f'{mode}.npy').astype(np.complex128)) ** 2
        # Capture coordinates of white ROI and target region relative to (400, 248).
        white = image[162*4:208*4, 104*4:149*4]
        bars = image[13*4:153*4, 42*4:182*4] / white.mean()
        ax = fig.add_axes([x, 0.46, 0.211, 0.315])
        ax.imshow(bars, cmap='gray', vmin=0, vmax=1.3, interpolation='antialiased')
        ax.axis('off')
        # A 45 x 20 capture-pixel horizontal band through the center of the white ROI.
        ax = fig.add_axes([x, 0.286, 0.211, 0.14])
        ax.imshow(white[13*4:33*4, :] / white.mean(), cmap='gray',
                  vmin=0.70, vmax=1.30, interpolation='antialiased')
        ax.axis('off')
        cv = float(rows[mode]['white_cv'])
        fig.text(x, 0.232, f'{cv:.2%}', fontsize=18, color=accent, weight='bold')
        fig.text(x, 0.198, 'flat-region variation', fontsize=10.5, color=muted)
    fig.add_artist(plt.Line2D((0.048, 0.952), (0.162, 0.162), color='#bbc6c7', lw=0.7))
    fig.text(0.048, 0.118, 'Each fit learns the object, pupil and LED gains. Only the treatment of the additive background changes.',
             size=10.8, color=ink)
    fig.text(0.048, 0.081, 'Intensity divided by the mean in the white patch. The top row uses a grayscale range of 0–1.3. The bottom row',
             size=10.8, color=muted)
    fig.text(0.048, 0.049, 'shows a strip of the white patch at 0.7–1.3. Variation is the standard deviation divided by the mean over the full patch.',
             size=10.8, color=muted)
    fig.savefig(folder / 'comparison.png')
    plt.close(fig)


if __name__ == '__main__':
    main()
