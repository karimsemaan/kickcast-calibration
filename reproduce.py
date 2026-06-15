#!/usr/bin/env python3
"""Reproduce the KickCast calibration headline (log-loss 1.347 -> 1.093) from the
raw model probabilities in data/, with NO model and NO features.

Pipeline (identical to the published study):
  1. Load the saved model's predicted probabilities + true outcomes for the
     2,324-match validation split and the 64-match 2022 World Cup holdout.
  2. BEFORE: multiclass log-loss of the raw holdout probabilities.
  3. Fit a per-class isotonic calibrator on the VALIDATION split ONLY (the
     holdout is never seen during fitting), then row-renormalize.
  4. AFTER: log-loss of the recalibrated holdout probabilities.

Expected: before 1.3471, after 1.0932 (asserted to 1e-3).
"""
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import log_loss

EXPECT_BEFORE = 1.3470697
EXPECT_AFTER = 1.0931836
LABELS = [0, 1, 2]  # 0 = home win, 1 = draw, 2 = away win
PCOLS = ["p_home_win", "p_draw", "p_away_win"]


def load(path):
    df = pd.read_csv(path)
    p = df[PCOLS].to_numpy()
    # The CSVs store probabilities rounded to 8 decimals, so row sums drift by
    # ~1e-8; renormalize back to exact distributions (these are predict_proba
    # outputs, which sum to 1 before rounding).
    p = p / p.sum(axis=1, keepdims=True)
    return p, df["outcome"].to_numpy().astype(int)


def fit_isotonic(p, y):
    """One isotonic regressor per class, fit on (predicted prob, was-this-class)."""
    isos = []
    for k in range(3):
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        iso.fit(p[:, k], (y == k).astype(float))
        isos.append(iso)
    return isos


def apply_isotonic(isos, p):
    q = np.column_stack([isos[k].predict(p[:, k]) for k in range(3)])
    q = np.clip(q, 1e-6, 1.0)
    return q / q.sum(axis=1, keepdims=True)  # renormalize to a valid distribution


def main():
    p_val, y_val = load("data/validation_probs.csv")
    p_wc, y_wc = load("data/wc2022_holdout_probs.csv")
    print(f"validation split: {len(y_val)} matches   |   2022 WC holdout: {len(y_wc)} matches")

    before = log_loss(y_wc, p_wc, labels=LABELS)
    isos = fit_isotonic(p_val, y_val)
    after = log_loss(y_wc, apply_isotonic(isos, p_wc), labels=LABELS)

    print("\n2022 World Cup holdout - multiclass log-loss (lower is better)")
    print(f"  before (raw model):       {before:.4f}")
    print(f"  after  (isotonic recal):  {after:.4f}")
    print(f"  improvement:              {before - after:.4f}")

    assert abs(before - EXPECT_BEFORE) < 1e-3, f"before {before} != {EXPECT_BEFORE}"
    assert abs(after - EXPECT_AFTER) < 1e-3, f"after {after} != {EXPECT_AFTER}"
    print("\nOK: reproduced the published numbers (1.347 -> 1.093).")


if __name__ == "__main__":
    main()
