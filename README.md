# KickCast calibration — reproduce it yourself

The externally-verifiable companion to the **KickCast calibration study** on
[karimnsemaan.me/work/kickcast-calibration](https://karimnsemaan.me/work/kickcast-calibration).

KickCast is a World Cup match-prediction model (a 7-model ensemble + a PyTorch
net). Its headline calibration result is that **per-class isotonic recalibration
cuts the 2022 World Cup holdout multiclass log-loss from `1.347` to `1.093`**.

You do not have to take the site's word for it. This repo ships the model's raw
predicted probabilities and the true outcomes, and a script that recomputes the
before/after log-loss from scratch:

```bash
pip install -r requirements.txt
python reproduce.py
```

Expected output:

```
validation split: 2324 matches   |   2022 WC holdout: 64 matches

2022 World Cup holdout - multiclass log-loss (lower is better)
  before (raw model):       1.3471
  after  (isotonic recal):  1.0932
  improvement:              0.2539

OK: reproduced the published numbers (1.347 -> 1.093).
```

## What's in here

No model, no features, no team names, no dates — just the model's **output
probabilities** and the true result, anonymous by row index:

| file | rows | columns |
| --- | --- | --- |
| `data/validation_probs.csv` | 2,324 | `p_home_win, p_draw, p_away_win, outcome` |
| `data/wc2022_holdout_probs.csv` | 64 | `p_home_win, p_draw, p_away_win, outcome` |

`outcome` is `0` = home win, `1` = draw, `2` = away win. Each probability row
sums to 1. These are the exact arrays the published study scores; a fidelity
gate in the generator asserts the recomputed holdout log-loss matches the
study's `results.json` to 1e-6 (before) / 1e-4 (after) or nothing is written, so
these CSVs cannot silently drift from the published numbers.

## Method

1. The validation split (2,324 matches, chronologically before the World Cup) is
   used to **fit** a per-class [isotonic regression](https://scikit-learn.org/stable/modules/calibration.html)
   calibrator — one monotonic map per outcome, from predicted probability to
   empirical frequency.
2. The 64-match 2022 World Cup holdout is **never seen during fitting**. The
   calibrator is applied to the raw holdout probabilities, which are then
   row-renormalized back to a valid distribution.
3. Log-loss is computed on the raw vs. recalibrated holdout probabilities.

This is leakage-safe (the calibrator is fit only on past matches) and uses the
same `scikit-learn` isotonic implementation as the published study, so the
numbers reproduce exactly.

## Honest caveats

- **This is about calibration, not accuracy.** The result says the model's
  probabilities become more trustworthy, not that it picks more winners; the
  model's top-1 accuracy on this holdout sits near the always-home baseline.
  That trade-off is discussed in the full study.
- **n = 64 is a small holdout.** The improvement in log-loss and Brier score is
  robust, but the per-metric 95% bootstrap confidence intervals (and which of
  them cross zero) are reported in the full study on the site. Treat the single
  numbers here as one honest holdout, not a population estimate.
- The full 3,552-match test-set numbers and the reliability diagrams are in the
  [study write-up](https://karimnsemaan.me/work/kickcast-calibration) and its
  [report PDF](https://karimnsemaan.me/reports/kickcast-calibration-report.pdf).

## Links

- Study write-up: https://karimnsemaan.me/work/kickcast-calibration
- All published evals: https://karimnsemaan.me/measured
- Companion: the Kirby chatbot eval harness — https://github.com/karimsemaan/kirby-eval-harness
- Portfolio: https://karimnsemaan.me

## License

MIT © Karim Semaan
