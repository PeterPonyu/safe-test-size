"""Per-example losses and recalibration."""
import numpy as np

CLIP = 1e-3                 # probabilities are kept inside [0.001, 0.999]; this caps the log loss at 6.9 and so works against the effect we study


def log_loss(p, y, clip=CLIP):
    p = np.clip(np.asarray(p, float), clip, 1 - clip)
    y = np.asarray(y).reshape(-1, *[1] * (p.ndim - 1))
    return -np.where(y == 1, np.log(p), np.log1p(-p))


def brier(p, y):
    return (np.asarray(p, float) - np.asarray(y).reshape(-1, *[1] * (np.ndim(p) - 1))) ** 2


def absolute(p, y):
    return np.abs(np.asarray(p, float) - np.asarray(y).reshape(-1, *[1] * (np.ndim(p) - 1)))


def error(p, y):
    return ((np.asarray(p) > .5) != (np.asarray(y).reshape(-1, *[1] * (np.ndim(p) - 1)) == 1)).astype(float)


SCORES = {'log loss': log_loss, 'Brier score': brier, 'absolute error': absolute, 'error rate': error}


def odds(p, clip=CLIP):
    p = np.clip(np.asarray(p, float), clip, 1 - clip)
    return np.log(p) - np.log1p(-p)


def _logistic(Z, y, offset=0., steps=60):
    """Unpenalised logistic regression by Newton's method; tiny ridge for safety."""
    w = np.zeros(Z.shape[1])
    for _ in range(steps):
        q = 1 / (1 + np.exp(-(Z @ w + offset)))
        g = Z.T @ (y - q)
        step = np.linalg.solve(Z.T @ (Z * (q * (1 - q))[:, None]) + 1e-8 * np.eye(len(w)), g)
        w += step
        if np.abs(step).max() < 1e-9:
            break
    return w


def recalibrate(p_cal, y_cal, p_new, constant=()):
    """Platt scaling, one intercept and one slope per model, fitted on the calibration rows.
    -> new probabilities, slopes. Columns in `constant` (the base rate) have nothing to recalibrate."""
    out, slopes = np.array(p_new, float), np.full(p_cal.shape[1], np.nan)
    for k in range(p_cal.shape[1]):
        if k in constant or np.ptp(p_cal[:, k]) == 0:
            continue
        a, b = _logistic(np.column_stack([np.ones(len(y_cal)), odds(p_cal[:, k])]), y_cal)
        out[:, k], slopes[k] = 1 / (1 + np.exp(-(a + b * odds(p_new[:, k])))), b
    return out, slopes


def with_slope(p_cal, y_cal, p_new, slope):
    """The same model made over- or under-confident on purpose: recalibrated log-odds divided by `slope`, mean matched on the calibration rows.
    slope 1 is calibrated; 0.5 means the log-odds are twice too large."""
    out = np.array(p_new, float)
    for k in range(p_cal.shape[1]):
        if np.ptp(p_cal[:, k]) == 0:
            continue
        a, b = _logistic(np.column_stack([np.ones(len(y_cal)), odds(p_cal[:, k])]), y_cal)
        z = (a + b * odds(p_cal[:, k])) / slope
        lo, hi = -20., 20.
        for _ in range(60):                                                 # shift until the mean forecast equals the observed rate
            c = (lo + hi) / 2
            lo, hi = (c, hi) if (1 / (1 + np.exp(-(z + c)))).mean() < y_cal.mean() else (lo, c)
        out[:, k] = 1 / (1 + np.exp(-((a + b * odds(p_new[:, k])) / slope + c)))
    return out
