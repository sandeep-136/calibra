"""Probability metrics and three calibrators, written with NumPy only."""
import numpy as np

EPS = 1e-6


def clip(p):
    return np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)


def logit(p):
    p = clip(p)
    return np.log(p / (1 - p))


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35, 35)))


def brier(p, y):
    return float(np.mean((np.asarray(p, float) - np.asarray(y, float)) ** 2))


def log_loss(p, y):
    p, y = clip(p), np.asarray(y, float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def reliability(p, y, bins=10):
    """Equal-width bins. Returns a list of {lo, hi, n, mean_pred, frac_pos}; empty bins are skipped."""
    p, y = np.asarray(p, float), np.asarray(y, float)
    idx = np.minimum((p * bins).astype(int), bins - 1)
    out = []
    for b in range(bins):
        m = idx == b
        if m.any():
            out.append({"lo": b / bins, "hi": (b + 1) / bins, "n": int(m.sum()),
                        "mean_pred": float(p[m].mean()), "frac_pos": float(y[m].mean())})
    return out


def ece(p, y, bins=10):
    """Expected calibration error: sample-weighted gap between mean prediction and observed rate per bin."""
    rel = reliability(p, y, bins)
    n = sum(r["n"] for r in rel)
    return float(sum(r["n"] * abs(r["mean_pred"] - r["frac_pos"]) for r in rel) / n) if n else 0.0


def fit_platt(p, y, iters=50):
    """Platt scaling: fit sigmoid(a * logit(p) + b) by Newton's method on log loss."""
    x, y = logit(p), np.asarray(y, float)
    a, b = 1.0, 0.0

    def loss(a_, b_):
        return log_loss(sigmoid(a_ * x + b_), y)

    cur = loss(a, b)
    for _ in range(iters):
        q = sigmoid(a * x + b)
        w = q * (1 - q) + 1e-9
        g = np.array([np.sum((q - y) * x), np.sum(q - y)])
        h = np.array([[np.sum(w * x * x), np.sum(w * x)], [np.sum(w * x), np.sum(w)]]) + np.eye(2) * 1e-6
        step = np.linalg.solve(h, g)
        t = 1.0
        while t > 1e-4 and loss(a - t * step[0], b - t * step[1]) > cur + 1e-12:
            t /= 2  # backtrack so a step never makes the fit worse
        if t <= 1e-4:
            break
        a, b = a - t * step[0], b - t * step[1]
        cur = loss(a, b)
        if np.abs(t * step).max() < 1e-9:
            break
    return float(a), float(b)


def apply_platt(params, p):
    a, b = params
    return sigmoid(a * logit(p) + b)


def fit_temperature(p, y):
    """Temperature scaling: one parameter T, sigmoid(logit(p) / T), chosen by a grid then golden-section search."""
    x, y = logit(p), np.asarray(y, float)

    def loss(t):
        return log_loss(sigmoid(x / t), y)

    lo, hi = 0.05, 20.0
    for _ in range(80):
        m1, m2 = lo + (hi - lo) * 0.382, lo + (hi - lo) * 0.618
        if loss(m1) < loss(m2):
            hi = m2
        else:
            lo = m1
    return float((lo + hi) / 2)


def apply_temperature(t, p):
    return sigmoid(logit(p) / t)


def fit_isotonic(p, y):
    """Isotonic regression by pool-adjacent-violators. Returns (sorted scores, fitted values)."""
    p, y = np.asarray(p, float), np.asarray(y, float)
    order = np.argsort(p, kind="mergesort")
    xs, ys = p[order], y[order]
    vals, wts, ends = [], [], []
    for i, v in enumerate(ys):
        vals.append(float(v)); wts.append(1.0); ends.append(i)
        while len(vals) > 1 and vals[-2] >= vals[-1]:
            w = wts[-2] + wts[-1]
            vals[-2] = (vals[-2] * wts[-2] + vals[-1] * wts[-1]) / w
            wts[-2] = w; ends[-2] = ends[-1]
            vals.pop(); wts.pop(); ends.pop()
    fitted = np.empty(len(ys))
    start = 0
    for v, e in zip(vals, ends):
        fitted[start:e + 1] = v
        start = e + 1
    return xs, fitted


def apply_isotonic(model, p):
    xs, fitted = model
    return np.clip(np.interp(np.asarray(p, float), xs, fitted), EPS, 1 - EPS)


METHODS = {
    "raw": "Raw scores",
    "temperature": "Temperature scaling (1 parameter)",
    "platt": "Platt scaling (2 parameters)",
    "isotonic": "Isotonic regression (free-form)",
}


def calibrate_all(p_cal, y_cal, p_test):
    """Fit each calibrator on the calibration set and apply it to the test scores."""
    out = {"raw": clip(p_test)}
    out["temperature"] = apply_temperature(fit_temperature(p_cal, y_cal), p_test)
    out["platt"] = apply_platt(fit_platt(p_cal, y_cal), p_test)
    out["isotonic"] = apply_isotonic(fit_isotonic(p_cal, y_cal), p_test)
    return out


def score_all(preds, y):
    return {k: {"ece": ece(v, y), "brier": brier(v, y), "log_loss": log_loss(v, y)} for k, v in preds.items()}
