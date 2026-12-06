import json
import os
from functools import lru_cache

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import calib, evaluate, parse, sim

BASE = os.path.dirname(os.path.abspath(__file__))
COMMIT = (os.environ.get("RENDER_GIT_COMMIT") or "dev")[:7]

app = FastAPI(title="CalibrateLab", docs_url=None, redoc_url=None)


class Upload(BaseModel):
    text: str
    seed: int = 1


@lru_cache(maxsize=1)
def _bench():
    path = os.path.join(BASE, "bench.json")
    if os.path.exists(path):
        with open(path) as fh:
            return json.load(fh)
    return evaluate.run()


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    return Response(status_code=204)


@app.get("/api/health")
def health():
    return {"ok": True, "commit": COMMIT}


@app.get("/api/config")
def config():
    return {"presets": sim.PRESETS, "methods": calib.METHODS}


@app.get("/api/run")
def run(preset: str = "over", n_cal: int = 500, n_test: int = 5000, seed: int = 1):
    if preset not in sim.PRESETS:
        raise HTTPException(400, "Unknown preset.")
    if not 50 <= n_cal <= 20000:
        raise HTTPException(400, "Calibration set size must be between 50 and 20,000.")
    if not 500 <= n_test <= 20000:
        raise HTTPException(400, "Test set size must be between 500 and 20,000.")
    return sim.run(preset, n_cal, n_test, max(1, min(int(seed), 9999)))


@app.post("/api/upload")
def upload(b: Upload):
    try:
        p, y = parse.parse_rows(b.text[:2_000_000])
    except ValueError as e:
        raise HTTPException(400, str(e))
    rng = np.random.default_rng(max(1, min(int(b.seed), 9999)))
    idx = rng.permutation(len(p))
    half = len(p) // 2
    cal, test = idx[:half], idx[half:]
    out = sim.run_arrays(p[cal], y[cal], p[test], y[test])
    out["note"] = "Rows were split at random: half to fit each calibrator, half to measure it."
    return out


@app.get("/api/benchmark")
def benchmark():
    return _bench()


app.mount("/static", StaticFiles(directory=os.path.join(BASE, "static")), name="static")


@app.get("/")
def index():
    return FileResponse(os.path.join(BASE, "static", "index.html"))
