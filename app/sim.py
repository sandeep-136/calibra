"""Synthetic classifier outputs with a known amount of miscalibration."""
import numpy as np

from . import calib

# true log-odds ~ Normal(0, 1.6). The model reports sigmoid(slope * z + shift).
# slope > 1: overconfident. slope < 1: underconfident. shift != 0: biased.
PRESETS = {
    "good": {"label": "Already well calibrated", "slope": 1.0, "shift": 0.0,
             "about": "The score equals the true probability. Calibrating should change little."},
    "over": {"label": "Overconfident", "slope": 2.2, "shift": 0.0,
             "about": "Scores are pushed toward 0 and 1 more than the evidence supports."},
    "under": {"label": "Underconfident", "slope": 0.45, "shift": 0.0,
              "about": "Scores huddle near the middle even when the outcome is quite predictable."},
    "biased": {"label": "Biased high", "slope": 1.0, "shift": 1.2,
               "about": "Every score is too high, as if the base rate shifted after training."},
}
SPREAD = 1.6


def make(preset, n, rng):
    cfg = PRESETS[preset]
    z = rng.normal(0.0, SPREAD, n)
    y = (rng.random(n) < calib.sigmoid(z)).astype(float)
    p = calib.sigmoid(cfg["slope"] * z + cfg["shift"])
    return calib.clip(p), y


def run_arrays(p_cal, y_cal, p_test, y_test):
    preds = calib.calibrate_all(p_cal, y_cal, p_test)
    return {
        "scores": calib.score_all(preds, y_test),
        "curves": {k: calib.reliability(v, y_test, 10) for k, v in preds.items()},
        "n_cal": int(len(p_cal)), "n_test": int(len(p_test)),
        "base_rate_test": float(np.mean(y_test)),
    }


def run(preset, n_cal, n_test, seed):
    rng = np.random.default_rng(seed)
    p_cal, y_cal = make(preset, n_cal, rng)
    p_test, y_test = make(preset, n_test, rng)
    out = run_arrays(p_cal, y_cal, p_test, y_test)
    out.update({"preset": preset, "seed": seed})
    return out
