"""Pixel masks and nonnegative gain and offset calibration."""
import numpy as np
from scipy.optimize import minimize

EPSILON = 0.01


def mask_codes():
    """Return -1 for guard pixels. One class is support, three are query."""
    y, x = np.indices((144, 144))
    codes = 2 * ((y // 18) % 2) + (x // 18) % 2
    guard = (y % 18 < 3) | (y % 18 >= 15) | (x % 18 < 3) | (x % 18 >= 15)
    codes[guard] = -1
    assert np.all(np.bincount(codes[~guard]) == 2304)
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
