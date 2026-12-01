"""
Shared evaluation helpers for AeroSense AI.

Errors from the 12 stations at one hour, and from consecutive hours, are strongly
dependent, so confidence intervals resample whole 7-day BLOCKS of time (all stations
together), never individual rows.

Metrics are ratios of summed errors, so they can be bootstrapped cheaply.
Using the same seed for two calls gives the same resampled blocks, which makes
comparisons between two variants PAIRED.
"""
import numpy as np
import pandas as pd


def block_ids(times, block_days=7):
    """Integer block id (0, 1, 2, ...) for each timestamp, in `block_days`-day blocks."""
    t = pd.Series(pd.to_datetime(np.asarray(times)))
    return ((t - t.min()).dt.days // block_days).to_numpy().astype(int)


def _ratio_with_ci(num, den, blocks, n_boot=2000, seed=42):
    nb = int(blocks.max()) + 1
    sn = np.bincount(blocks, weights=num, minlength=nb)
    sd = np.bincount(blocks, weights=den, minlength=nb)
    idx = np.random.default_rng(seed).integers(0, nb, size=(n_boot, nb))
    boot = sn[idx].sum(axis=1) / sd[idx].sum(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return sn.sum() / sd.sum(), lo, hi


def skill_vs_reference(abs_err_model, abs_err_ref, blocks, n_boot=2000, seed=42):
    """MAE skill = 1 - MAE_model / MAE_reference, with block-bootstrap 95% CI.
    Returns (skill, ci_low, ci_high). 0 = no better than the reference."""
    r, lo, hi = _ratio_with_ci(abs_err_model, abs_err_ref, blocks, n_boot, seed)
    return 1 - r, 1 - hi, 1 - lo


def relative_change(abs_err_new, abs_err_base, blocks, n_boot=2000, seed=42):
    """Paired relative change in MAE of `new` versus `base`: MAE_new/MAE_base - 1.
    Negative = new is better. Returns (change, ci_low, ci_high)."""
    r, lo, hi = _ratio_with_ci(abs_err_new, abs_err_base, blocks, n_boot, seed)
    return r - 1, lo - 1, hi - 1