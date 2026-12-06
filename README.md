# CalibrateLab

When a classifier says 80%, is it right about 80% of the time? CalibrateLab draws a reliability diagram, computes ECE, Brier score and log loss, and compares three ways of fixing probabilities: temperature scaling, Platt scaling and isotonic regression. Use simulated models with a known flaw, or paste your own `score,label` rows.

Live demo: https://calibratelab.onrender.com (free hosting, the first load after idle can take up to a minute)

![Reliability diagram on a phone](docs/mobile-chart.png)

## What is in it

- Metrics from scratch with NumPy: Brier score, log loss, equal-width-bin ECE, reliability bins.
- Temperature scaling (1 parameter, golden-section search), Platt scaling (2 parameters, damped Newton's method on log loss), isotonic regression (pool-adjacent-violators). No scikit-learn.
- Four simulated settings: well calibrated, overconfident, underconfident, biased high. True log-odds are drawn from a normal distribution, and the model reports a stretched, squeezed or shifted copy.
- Every fix is fit on one set of rows and scored on a different set.
- A benchmark of average test ECE over 150 repeated draws per cell, by calibration-set size (below).
- A box to paste your own rows: half fit the fix, half measure it.

## Benchmark (generated data)

Average ECE on 5,000 fresh test rows. Regenerate with `python -m app.evaluate`.

| Setting | Fit rows | Raw | Temperature | Platt | Isotonic |
|---|---|---|---|---|---|
| Well calibrated | 100 | 1.4% | 3.0% | 4.4% | 6.7% |
| Well calibrated | 500 | 1.4% | 1.7% | 2.4% | 3.7% |
| Well calibrated | 5,000 | 1.5% | 1.5% | 1.5% | 1.9% |
| Overconfident | 100 | 11.3% | 3.0% | 4.4% | 6.7% |
| Overconfident | 500 | 11.3% | 1.7% | 2.4% | 3.7% |
| Overconfident | 5,000 | 11.3% | 1.5% | 1.5% | 1.9% |
| Underconfident | 100 | 11.1% | 3.0% | 4.4% | 6.7% |
| Underconfident | 500 | 11.1% | 1.7% | 2.4% | 3.7% |
| Underconfident | 5,000 | 11.1% | 1.5% | 1.5% | 1.9% |
| Biased high | 100 | 19.7% | 15.3% | 4.4% | 6.7% |
| Biased high | 500 | 19.6% | 14.7% | 2.4% | 3.7% |
| Biased high | 5,000 | 19.7% | 14.8% | 1.5% | 1.9% |

What it shows in this setup:

- With a few hundred rows or more, temperature scaling fixes over- and underconfidence with the least noise, because it has only one parameter.
- Temperature scaling cannot fix a shifted base rate (biased high). Platt and isotonic can.
- Isotonic regression needs more rows. On scores that were already well calibrated, fitting it on 100 rows made them worse (6.7% vs 1.4%).
- With 5,000 test rows, ECE has a noise floor of about 1.5%, so differences below that are not meaningful.

## Limits

- The data is simulated and simple. Real models have messier errors, and calibration can drift again when the data shifts.
- ECE depends on the binning (10 equal-width bins here).
- Calibration does not change how well a model ranks cases. It changes whether the numbers can be read as probabilities.
- Pasted rows should come from data the model did not train on.

## Run it

```
pip install -r requirements-dev.txt
python -m app.evaluate
uvicorn app.main:app --port 8000
pytest
```

Tests (16) cover the metrics on hand-computed values, recovery of a known Platt mapping, the isotonic monotone and pooling properties, input validation and the API.

A project by Sandeep Sagar
