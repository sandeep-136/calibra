"""Benchmark: average test-set ECE for each method, over many repeated draws, by calibration-set size."""
import json
import os

import numpy as np

from . import calib, sim

SIZES = [100, 500, 5000]
REPEATS = 150
N_TEST = 5000
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bench.json")


def run(repeats=REPEATS, sizes=SIZES, n_test=N_TEST, seed=11):
    res = {}
    for preset in sim.PRESETS:
        res[preset] = {}
        for n in sizes:
            acc = {k: [] for k in calib.METHODS}
            for r in range(repeats):
                rng = np.random.default_rng(seed * 100003 + r * 17 + n)
                pc, yc = sim.make(preset, n, rng)
                pt, yt = sim.make(preset, n_test, rng)
                preds = calib.calibrate_all(pc, yc, pt)
                for k, v in preds.items():
                    acc[k].append(calib.ece(v, yt))
            res[preset][str(n)] = {k: float(np.mean(v)) for k, v in acc.items()}
    return {"repeats": repeats, "n_test": n_test, "sizes": sizes, "metric": "ECE, 10 equal-width bins",
            "by_preset": res}


if __name__ == "__main__":
    b = run()
    with open(OUT, "w") as fh:
        json.dump(b, fh)
    print("wrote", OUT)
