"""Evaluate the withheld July captures. Requires NumPy and SciPy."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
EPSILON = 0.01


def mask_codes():
    """Return -1 for guard pixels. One class is support, three are query."""
    y, x = np.indices((224, 224))
    codes = 2 * ((y // 28) % 2) + (x // 28) % 2
    guard = (y % 28 < 3) | (y % 28 >= 25) | (x % 28 < 3) | (x % 28 >= 25)
    codes[guard] = -1
    assert np.all(np.bincount(codes[~guard]) == 7744)
    return codes.astype('int8')


def amplitude(y):
    return np.sqrt((y + EPSILON).clip(min=0.))


def calibrate(p, y, affine):
    """Calibrate nonnegative gain and optionally offset on support pixels only.

    The amplitude squared error is convex in the two linear coefficients.
    Rescale columns using the support pixels to improve conditioning.
    """
    scale_p = max(float(p.mean()), 1e-12)
    scale_y = max(float(y.mean()), 1e-5)
    factor = (EPSILON + scale_y) / scale_y**2
    u, a = p / scale_p, amplitude(y)

    def evaluate(z):
        pred = np.sqrt(scale_y * (z[0]*u + z[1]) + EPSILON)
        d = (pred - a) / pred
        return (float(factor * np.mean((pred - a)**2)),
                factor * scale_y * np.array([np.mean(u*d), d.mean()]))

    opt = minimize(evaluate, np.array([1., 0.]), method='L-BFGS-B', jac=True,
                   bounds=[(0., None), (0., None if affine else 0.)],
                   options={'ftol': 1e-14, 'gtol': 1e-10, 'maxiter': 150})
    # Independently check stationarity on the feasible set.
    grad = evaluate(opt.x)[1]
    residual = np.where(opt.x > 1e-10, grad, np.minimum(grad, 0.))
    if not affine:
        residual[1] = 0.
    assert np.max(np.abs(residual)) < 1e-6, (opt, grad)
    return float(opt.x[0]*scale_y/scale_p), float(opt.x[1]*scale_y)


def spatial_scores(y, p, codes):
    rows = []
    for phase in range(4):
        support = codes == phase
        query = (codes >= 0) & ~support
        py, yy = p[support], y[support]
        ptest, ytest = p[query], y[query]
        a = amplitude(ytest)
        # Training-independent null prediction fitted on the same support.
        flat = max(float(amplitude(yy).mean()), np.sqrt(EPSILON))
        flat_mse = float(np.mean((a - flat)**2))
        for affine in [True, False]:
            gain, offset = calibrate(py, yy, affine)
            q = ptest*gain + offset
            rows.append(dict(
                calibration='affine' if affine else 'gain',
                phase=phase, gain=gain, offset=offset,
                amplitude_mse=float(np.mean((amplitude(q) - a)**2)),
                intensity_mse=float(np.mean((q - ytest)**2)), flat_mse=flat_mse,
            ))
    return rows


def write_csv(path, rows):
    with path.open('w', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def score_folder(folder, codes):
    info = json.loads((folder.parent/'views.json').read_text())
    names = info['withhold']
    Y = np.load(folder.parent/'held.npy').astype('float64')
    P = np.load(folder/'pred.npy').astype('float64')
    assert len(names) == len(Y) == len(P) == 32
    assert P.min() >= -1e-5
    P = P.clip(min=0.)
    views = []
    phases = []
    for name, y, p in zip(names, Y, P, strict=True):
        base = dict(fold=info['fold'], mode=folder.name, filename=name, ring=int(name[4:6]))
        local = spatial_scores(y, p, codes)
        phases.extend([{**base, **row} for row in local])
        for calibration in ['affine','gain']:
            subset = [row for row in local if row['calibration'] == calibration]
            fields = ['amplitude_mse', 'intensity_mse', 'flat_mse']
            means = {k: float(np.mean([r[k] for r in subset])) for k in fields}
            means['relative_mse'] = means['amplitude_mse']/means['flat_mse']
            views.append(dict(**base, calibration=calibration, **means))
    write_csv(folder/'phases.csv', phases)
    write_csv(folder/'views.csv', views)
    return views


def summarize(rows):
    metrics = ['amplitude_mse', 'intensity_mse', 'flat_mse', 'relative_mse']
    def agg(sample):
        return {k: float(np.mean([r[k] for r in sample])) for k in metrics}
    assert set(r['ring'] for r in rows) == {1,2,4,5,6}
    rings = {f'ring{i}':agg([r for r in rows if r['ring']==i]) for i in (1,2,4,5,6)}
    return {'equal_led':agg(rows),'equal_ring':agg(list(rings.values())),**rings}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=HERE/'results')
    parser.add_argument('--refresh', action='store_true', help='Recompute all stored scores.')
    args = parser.parse_args()
    codes = mask_codes()
    np.save(args.results/'mask_codes.npy', codes)
    results = []
    for fit in sorted(args.results.glob('fold*/*/fit.json')):
        folder = fit.parent
        if args.refresh or not (folder/'views.csv').exists():
            score_folder(folder, codes)
        with (folder/'views.csv').open() as f:
            for row in csv.DictReader(f):
                for k in ('fold', 'ring'):
                    row[k] = int(row[k])
                for k in ('amplitude_mse','intensity_mse','flat_mse','relative_mse'):
                    row[k] = float(row[k])
                results.append(row)
    if not results:
        raise SystemExit('No complete fits found')
    write_csv(args.results/'views.csv', results)
    summary = []
    for mode in sorted({r['mode'] for r in results}):
        for cal in ['affine','gain']:
            sample = [r for r in results if r['mode'] == mode and r['calibration'] == cal]
            for fold in sorted({r['fold'] for r in sample}) + ['pooled']:
                sub = [r for r in sample if fold == 'pooled' or fold == r['fold']]
                for grouping, values in summarize(sub).items():
                    summary.append(dict(fold=fold, mode=mode, calibration=cal, group=grouping,
                                        views=len(sub) if grouping.startswith('equal') else
                                        sum(r['ring']==int(grouping[-1]) for r in sub), **values))
                    if grouping == 'equal_led':
                        print(mode, cal, fold, len(sub), values)
    write_csv(args.results/'summary.csv', summary)


if __name__ == '__main__':
    main()
