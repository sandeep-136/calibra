import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import calib, parse, sim
from app.main import app

client = TestClient(app)


def test_brier_and_logloss_known_values():
    assert calib.brier([0.5, 0.5], [1, 0]) == pytest.approx(0.25)
    assert calib.log_loss([0.5, 0.5], [1, 0]) == pytest.approx(np.log(2))


def test_ece_zero_when_bins_match_rates():
    p = np.array([0.25] * 4 + [0.75] * 4)
    y = np.array([1, 0, 0, 0, 1, 1, 1, 0])
    assert calib.ece(p, y) == pytest.approx(0.0)


def test_ece_known_gap():
    assert calib.ece([0.9] * 10, [1] * 5 + [0] * 5) == pytest.approx(0.4)


def test_reliability_skips_empty_bins_and_edge_of_one():
    rel = calib.reliability([0.0, 1.0], [0, 1], bins=10)
    assert [r["n"] for r in rel] == [1, 1] and rel[-1]["hi"] == 1.0


def test_platt_recovers_known_mapping():
    rng = np.random.default_rng(0)
    z = rng.normal(0, 1.5, 20000)
    y = (rng.random(20000) < calib.sigmoid(z)).astype(float)
    p = calib.sigmoid(2.0 * z + 0.5)  # true mapping back is logit/2 - 0.25
    a, b = calib.fit_platt(p, y)
    assert a == pytest.approx(0.5, abs=0.06) and b == pytest.approx(-0.25, abs=0.08)


def test_platt_never_worse_than_identity_on_its_training_data():
    rng = np.random.default_rng(3)
    p, y = sim.make("over", 80, rng)
    params = calib.fit_platt(p, y)
    assert calib.log_loss(calib.apply_platt(params, p), y) <= calib.log_loss(p, y) + 1e-9


def test_temperature_above_one_for_overconfident_below_one_for_under():
    rng = np.random.default_rng(1)
    assert calib.fit_temperature(*sim.make("over", 8000, rng)) > 1.5
    assert calib.fit_temperature(*sim.make("under", 8000, rng)) < 0.8


def test_isotonic_is_monotone_and_pools_violations():
    xs, f = calib.fit_isotonic([0.1, 0.2, 0.3, 0.4], [1, 0, 1, 0])
    assert np.all(np.diff(f) >= -1e-12)
    assert list(f) == pytest.approx([0.5, 0.5, 0.5, 0.5])


def test_isotonic_matches_bruteforce_pav_on_random_data():
    rng = np.random.default_rng(5)
    p = rng.random(60); y = (rng.random(60) < p).astype(float)
    xs, f = calib.fit_isotonic(p, y)
    assert np.all(np.diff(f) >= -1e-12)
    assert f.mean() == pytest.approx(y.mean())  # pooling preserves the total


def test_calibrating_fixes_overconfidence_with_enough_data():
    out = sim.run("over", 5000, 5000, 3)["scores"]
    assert out["raw"]["ece"] > 0.08
    assert out["temperature"]["ece"] < 0.03 and out["platt"]["ece"] < 0.03


def test_isotonic_is_worse_than_raw_on_good_scores_with_tiny_calibration_set():
    pc, yc = sim.make("good", 100, np.random.default_rng(2))
    rng = np.random.default_rng(99)
    pt, yt = sim.make("good", 5000, rng)
    preds = calib.calibrate_all(pc, yc, pt)
    assert calib.ece(preds["isotonic"], yt) > calib.ece(preds["raw"], yt)


def test_run_is_deterministic_for_a_seed():
    assert sim.run("under", 300, 1000, 4) == sim.run("under", 300, 1000, 4)


def test_parse_accepts_header_and_rejects_bad_rows():
    rows = "score,label\n" + "\n".join(f"{i/100:.2f},{i%2}" for i in range(1, 80))
    p, y = parse.parse_rows(rows)
    assert len(p) == 79
    with pytest.raises(ValueError, match="between 0 and 1"):
        parse.parse_rows("0.5,1\n1.5,0\n" * 40)
    with pytest.raises(ValueError, match="0 or 1"):
        parse.parse_rows("0.5,2\n" * 70)
    with pytest.raises(ValueError, match="at least"):
        parse.parse_rows("0.5,1\n0.4,0")
    with pytest.raises(ValueError, match="same"):
        parse.parse_rows("0.5,1\n" * 70)


def test_api_run_and_validation():
    r = client.get("/api/run?preset=over&n_cal=400&n_test=1000&seed=2")
    assert r.status_code == 200 and set(r.json()["scores"]) == set(calib.METHODS)
    assert client.get("/api/run?preset=nope").status_code == 400
    assert client.get("/api/run?n_cal=5").status_code == 400
    assert client.get("/api/run?n_test=100000").status_code == 400


def test_api_upload_roundtrip_and_errors():
    rng = np.random.default_rng(8)
    p, y = sim.make("over", 600, rng)
    text = "score,label\n" + "\n".join(f"{a:.4f},{int(b)}" for a, b in zip(p, y))
    r = client.post("/api/upload", json={"text": text, "seed": 1})
    assert r.status_code == 200 and r.json()["n_cal"] == 300 and r.json()["n_test"] == 300
    bad = client.post("/api/upload", json={"text": "hello"})
    assert bad.status_code == 400


def test_health_and_benchmark_file():
    assert client.get("/api/health").json()["ok"] is True
    assert client.get("/api/benchmark").status_code == 200
