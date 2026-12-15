"""Post-inference scoring, only for the supplied synthetic chart."""
from pathlib import Path
import json
import numpy as np

HERE = Path(__file__).resolve().parent


def score(amplitude):
    target = np.load(HERE / "target.npy", allow_pickle=False)
    meta = json.loads((HERE / "chart.json").read_text())
    image = amplitude.astype(np.float64)**2
    x0, y0, x1, y1 = meta["white_rect"]
    white = image[y0:y1, x0:x1].mean()
    peaks = {"plain": [], "planted": []}
    along = np.arange(-22, 23)[None, :]
    for square in meta["squares"]:
        if square["kind"] not in peaks:
            continue
        d = np.arange(14)[:, None] + int(np.ceil(square["half"]))
        for dx, dy in [(1,0), (-1,0), (0,1), (0,-1)]:
            x = square["cx"] + dx*d - dy*along
            y = square["cy"] + dy*d + dx*along
            peaks[square["kind"]].append(image[y,x].mean(axis=1).max())
    assert len(peaks["plain"]) == 12 and len(peaks["planted"]) == 8
    im = image / meta["clear_amplitude"]**2
    ref = (target.astype(float) / meta["clear_amplitude"])**2
    errors, gaps = [], 0
    for bar in meta["bars"]:
        if (bar["group"], bar["element"]) != (9, 3):
            continue
        x, y, pitch = bar["cx"], bar["cy"], bar["pitch"]
        radius = int(np.ceil(1.35 * pitch))
        q = np.s_[y-radius:y+radius+1, x-radius:x+radius+1]
        errors.append(np.sqrt(np.mean((im[q]-ref[q])**2)))
        v,u = np.mgrid[-radius:radius+1, -radius:radius+1]
        if bar["axis"] == "Y":
            u,v = v,u
        levels = [im[q][(abs(v) <= 0.6*pitch) & (abs(u-k*pitch) <= pitch/8)].mean()
                  for k in (-1, -0.5, 0, 0.5, 1)]
        gaps += sum(int(levels[k] > max(levels[k-1], levels[k+1])) for k in [1,3])
    assert len(errors) == 2
    return dict(halo_percent=float((np.mean(peaks["plain"])/white-1)*100),
                planted_rim_percent=float((np.mean(peaks["planted"])/white-1)*100),
                finest_gaps_of_four=gaps, finest_intensity_rmse=float(np.mean(errors)),
                whole_amplitude_rmse=float(np.sqrt(np.mean((target-amplitude)**2))))
