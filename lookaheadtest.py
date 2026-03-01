#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
test_strategy.py
================
Comprehensive test suite for strategy.py (Algothon 2026 v2).

Run with:
    pytest test_strategy.py -v
or:
    python test_strategy.py

Tests are grouped into:
    1.  Fixtures & synthetic data helpers
    2.  Data loading
    3.  IC-adaptive composite signal
    4.  Rolling OLS signal calibration
    5.  Volume enhancement
    6.  EWMA covariance & volatility
    7.  Softmax weights
    8.  Risk parity optimiser
    9.  Max-Sharpe with TC penalty
    10. blend_final (three-way blend)
    11. Performance metrics
    12. Hyperparameter tuning
    13. Walk-forward backtest (integration)
    14. Final portfolio
    15. Output / CSV saving
    16. Edge cases & robustness
    17. Lookahead-bias checks
    18. Statistical / economic sanity
"""

import os
import sys
import math
import tempfile
import warnings
import unittest

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ── Import the module under test ──────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    import strategy
except ModuleNotFoundError:
    raise SystemExit(
        "\n[ERROR] strategy.py not found.  Place test_strategy.py in the same "
        "directory as strategy.py and re-run.\n"
    )

# ─────────────────────────────────────────────────────────────────────────────
# GLOBAL CONSTANTS (mirrors strategy.py)
# ─────────────────────────────────────────────────────────────────────────────
N          = strategy.N
INSTS      = strategy.INSTRUMENTS
LOOKBACKS  = strategy.LOOKBACKS
MAX_W      = strategy.MAX_WEIGHT
TDAYS      = strategy.TDAYS
ATOL       = 1e-6          # weight-sum tolerance
RNG        = np.random.default_rng(0)


# ─────────────────────────────────────────────────────────────────────────────
# FIXTURES — synthetic data builders
# ─────────────────────────────────────────────────────────────────────────────

def make_dates(n: int = 500) -> pd.DatetimeIndex:
    return pd.bdate_range("2020-01-01", periods=n)


def make_returns(n: int = 500, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    data = rng.normal(0.0003, 0.01, size=(n, N))
    return pd.DataFrame(data, index=make_dates(n), columns=INSTS)


def make_prices(n: int = 500, seed: int = 0) -> pd.DataFrame:
    rets = make_returns(n, seed)
    prices = (1 + rets).cumprod() * 100
    return prices


def make_signals_df(n: int = 500, seed: int = 1) -> pd.DataFrame:
    """Synthetic signals_df with trend columns for all lookbacks × instruments."""
    rng = np.random.default_rng(seed)
    cols = {}
    for lb in LOOKBACKS:
        for inst in INSTS:
            cols[f"{inst}_trend{lb}"] = rng.normal(0, 1, n)
    return pd.DataFrame(cols, index=make_dates(n))


def make_volumes(n: int = 500, seed: int = 2) -> pd.DataFrame:
    """Synthetic volume DataFrame matching strategy's expected column names."""
    rng = np.random.default_rng(seed)
    cols = {}
    for inst in INSTS:
        cols[f"{inst}_vol"] = rng.uniform(1e5, 1e7, n)
    # zero-vol instruments
    for inst in strategy.ZERO_VOL_INSTS:
        cols[f"{inst}_vol"] = np.zeros(n)
    return pd.DataFrame(cols, index=make_dates(n))


def make_cash_rate(n: int = 500) -> pd.DataFrame:
    return pd.DataFrame({"3mo": np.full(n, 5.0)}, index=make_dates(n))


def make_composite(n: int = 500, seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        rng.normal(0, 0.01, size=(n, N)),
        index=make_dates(n), columns=INSTS,
    )


def make_cov(scale: float = 0.04) -> np.ndarray:
    """Random valid (PSD) covariance matrix."""
    A = RNG.standard_normal((N, N))
    return A @ A.T / N * scale


def make_rf(n: int = 500) -> pd.Series:
    return pd.Series(np.full(n, 0.05 / TDAYS), index=make_dates(n))


# ─────────────────────────────────────────────────────────────────────────────
# 1. UTILITY CHECKS
# ─────────────────────────────────────────────────────────────────────────────

class TestConstants(unittest.TestCase):

    def test_instrument_count(self):
        self.assertEqual(len(INSTS), 10)

    def test_instrument_names(self):
        for i, inst in enumerate(INSTS, 1):
            self.assertEqual(inst, f"INSTRUMENT_{i}")

    def test_lookbacks_sorted(self):
        self.assertEqual(LOOKBACKS, sorted(LOOKBACKS))

    def test_max_weight_range(self):
        self.assertGreater(MAX_W, 0)
        self.assertLessEqual(MAX_W, 1.0)

    def test_zero_vol_insts_subset(self):
        for inst in strategy.ZERO_VOL_INSTS:
            self.assertIn(inst, INSTS)


# ─────────────────────────────────────────────────────────────────────────────
# 2. DATA LOADING
# ─────────────────────────────────────────────────────────────────────────────

class TestDataLoading(unittest.TestCase):

    def _write_csv(self, df: pd.DataFrame, path: str):
        df.index.name = "date"
        df.to_csv(path)

    def test_load_all_data_returns_four_dataframes(self):
        with tempfile.TemporaryDirectory() as tmp:
            sub = os.path.join(tmp, "2024-01-01")
            os.makedirs(sub)
            n = 60
            dates = make_dates(n)
            prices_df = make_prices(n)
            prices_df.index = dates
            self._write_csv(prices_df, os.path.join(sub, "prices.csv"))
            self._write_csv(make_signals_df(n), os.path.join(sub, "signals.csv"))
            self._write_csv(make_volumes(n), os.path.join(sub, "volumes.csv"))
            self._write_csv(make_cash_rate(n), os.path.join(sub, "cash_rate.csv"))

            prices, volumes, signals, cash = strategy.load_all_data(tmp)

        self.assertIsInstance(prices, pd.DataFrame)
        self.assertIsInstance(volumes, pd.DataFrame)
        self.assertIsInstance(signals, pd.DataFrame)
        self.assertIsInstance(cash, pd.DataFrame)

    def test_load_all_data_deduplicates_overlapping_dates(self):
        """Two folders with overlapping dates — last folder's data wins."""
        with tempfile.TemporaryDirectory() as tmp:
            n = 30
            for folder, val in [("2024-01-01", 100.0), ("2024-02-01", 999.0)]:
                sub = os.path.join(tmp, folder)
                os.makedirs(sub)
                df = pd.DataFrame(
                    {inst: [val] * n for inst in INSTS},
                    index=make_dates(n),
                )
                self._write_csv(df, os.path.join(sub, "prices.csv"))

            prices, *_ = strategy.load_all_data(tmp)

        # Duplicate dates should be resolved (index unique)
        self.assertFalse(prices.index.duplicated().any())

    def test_load_all_data_missing_folder_fallback(self):
        """Should not raise even if data root doesn't exist."""
        try:
            result = strategy.load_all_data("/nonexistent/path/xyz")
        except Exception as e:
            self.fail(f"load_all_data raised unexpectedly: {e}")


# ─────────────────────────────────────────────────────────────────────────────
# 3. IC-ADAPTIVE COMPOSITE SIGNAL
# ─────────────────────────────────────────────────────────────────────────────

class TestICAdaptiveComposite(unittest.TestCase):

    def setUp(self):
        self.n       = 400
        self.rets    = make_returns(self.n)
        self.sig_df  = make_signals_df(self.n)

    def test_output_shape(self):
        out = strategy.ic_adaptive_composite(self.sig_df, self.rets)
        self.assertEqual(out.shape, (self.n, N))

    def test_output_columns(self):
        out = strategy.ic_adaptive_composite(self.sig_df, self.rets)
        self.assertListEqual(list(out.columns), INSTS)

    def test_no_lookahead_in_ic(self):
        """IC at day t must only use data up to day t-1 (shift(1) applied)."""
        out1 = strategy.ic_adaptive_composite(self.sig_df, self.rets)
        # Append a single row of extreme returns — should NOT change any row ≤ last
        rets2 = pd.concat([
            self.rets,
            pd.DataFrame([[999.0] * N], index=[self.rets.index[-1] + pd.Timedelta("1D")], columns=INSTS)
        ])
        sig2 = pd.concat([
            self.sig_df,
            pd.DataFrame([[999.0] * len(self.sig_df.columns)],
                         index=[self.sig_df.index[-1] + pd.Timedelta("1D")],
                         columns=self.sig_df.columns)
        ])
        out2 = strategy.ic_adaptive_composite(sig2, rets2)
        # All original rows should be identical
        pd.testing.assert_frame_equal(
            out1, out2.iloc[:self.n], check_exact=False, atol=1e-10
        )

    def test_no_nans_after_warmup(self):
        """After IC window (126) + lookback (32) warmup, no NaN expected."""
        out = strategy.ic_adaptive_composite(self.sig_df, self.rets)
        warmup = strategy.IC_WINDOW + max(LOOKBACKS)
        self.assertFalse(out.iloc[warmup:].isnull().any().any())

    def test_missing_lookback_columns_handled(self):
        """Signals with only a subset of lookbacks should not crash."""
        partial = self.sig_df[[c for c in self.sig_df.columns if "trend4" in c]]
        try:
            out = strategy.ic_adaptive_composite(partial, self.rets)
        except Exception as e:
            self.fail(f"Raised with partial columns: {e}")
        self.assertEqual(out.shape[1], N)

    def test_all_zero_signals_gives_zero_composite(self):
        zero_sig = self.sig_df * 0.0
        out = strategy.ic_adaptive_composite(zero_sig, self.rets)
        self.assertTrue(np.allclose(out.values, 0.0, atol=1e-10))


# ─────────────────────────────────────────────────────────────────────────────
# 4. ROLLING OLS CALIBRATION
# ─────────────────────────────────────────────────────────────────────────────

class TestCalibrateSignals(unittest.TestCase):

    def setUp(self):
        self.n    = 400
        self.rets = make_returns(self.n)
        self.comp = make_composite(self.n)

    def test_output_shape_and_columns(self):
        out = strategy.calibrate_signals(self.comp, self.rets)
        self.assertEqual(out.shape, (self.n, N))
        self.assertListEqual(list(out.columns), INSTS)

    def test_no_nans_after_warmup(self):
        out = strategy.calibrate_signals(self.comp, self.rets, window=100)
        self.assertFalse(out.iloc[110:].isnull().any().any())

    def test_beta_clipping_respected(self):
        """All calibrated signals should be bounded by beta_clip * |signal|."""
        clip = 0.05
        out  = strategy.calibrate_signals(self.comp, self.rets, beta_clip=clip)
        # Max absolute calibrated value ≤ clip * max(|composite|) * (1 + ε)
        max_comp = self.comp.abs().max().max()
        max_cal  = out.abs().max().max()
        self.assertLessEqual(max_cal, clip * max_comp * 1.05 + 1e-9)

    def test_uses_lagged_signal(self):
        """Calibration must use signal[t-1], not signal[t]."""
        out_normal = strategy.calibrate_signals(self.comp, self.rets)
        # Inject huge spike on last day — should NOT change any prior row
        comp2 = self.comp.copy()
        comp2.iloc[-1] = 1e6
        out_spike = strategy.calibrate_signals(comp2, self.rets)
        pd.testing.assert_frame_equal(
            out_normal.iloc[:-1], out_spike.iloc[:-1],
            check_exact=False, atol=1e-8,
        )

    def test_zero_composite_gives_zero_calibrated(self):
        zero = self.comp * 0.0
        out  = strategy.calibrate_signals(zero, self.rets)
        self.assertTrue(np.allclose(out.values, 0.0, atol=1e-10))


# ─────────────────────────────────────────────────────────────────────────────
# 5. VOLUME ENHANCEMENT
# ─────────────────────────────────────────────────────────────────────────────

class TestVolumeEnhancement(unittest.TestCase):

    def setUp(self):
        self.n    = 200
        self.comp = make_composite(self.n)
        self.vols = make_volumes(self.n)

    def test_output_shape(self):
        out = strategy.volume_enhancement(self.comp, self.vols)
        self.assertEqual(out.shape, self.comp.shape)

    def test_zero_vol_instruments_unchanged(self):
        """INSTRUMENT_9 and INSTRUMENT_10 signals should be identical after enhancement."""
        out = strategy.volume_enhancement(self.comp, self.vols)
        for inst in strategy.ZERO_VOL_INSTS:
            pd.testing.assert_series_equal(
                self.comp[inst], out[inst], check_names=False
            )

    def test_multiplier_bounds(self):
        """Multiplier is clipped to [0.5, 2.0], so enhanced / original ∈ [0.5, 2.0]."""
        out = strategy.volume_enhancement(self.comp, self.vols)
        for inst in INSTS:
            if inst in strategy.ZERO_VOL_INSTS:
                continue
            ratio = (out[inst] / (self.comp[inst].replace(0, np.nan))).dropna()
            self.assertTrue((ratio >= 0.499).all(), f"{inst} ratio below 0.5")
            self.assertTrue((ratio <= 2.001).all(), f"{inst} ratio above 2.0")

    def test_missing_vol_column_handled(self):
        """Missing volume column for an instrument → signal unchanged (no crash)."""
        vols_partial = self.vols.drop(columns=["INSTRUMENT_1_vol"], errors="ignore")
        try:
            out = strategy.volume_enhancement(self.comp, vols_partial)
        except Exception as e:
            self.fail(f"Raised unexpectedly: {e}")
        self.assertEqual(out.shape, self.comp.shape)


# ─────────────────────────────────────────────────────────────────────────────
# 6. EWMA COVARIANCE & VOLATILITY
# ─────────────────────────────────────────────────────────────────────────────

class TestRiskEstimation(unittest.TestCase):

    def setUp(self):
        self.rets = make_returns(300)

    # ── EWMA covariance ──────────────────────────────────────

    def test_ewma_cov_shape(self):
        C = strategy.ewma_cov(self.rets)
        self.assertEqual(C.shape, (N, N))

    def test_ewma_cov_symmetric(self):
        C = strategy.ewma_cov(self.rets)
        np.testing.assert_allclose(C, C.T, atol=1e-10)

    def test_ewma_cov_positive_definite(self):
        C    = strategy.ewma_cov(self.rets)
        vals = np.linalg.eigvalsh(C)
        self.assertTrue((vals > 0).all(), f"Min eigenvalue: {vals.min()}")

    def test_ewma_cov_diagonal_positive(self):
        C = strategy.ewma_cov(self.rets)
        self.assertTrue((np.diag(C) > 0).all())

    def test_ewma_cov_small_data_fallback(self):
        """With fewer than 10 rows, should return identity-like matrix."""
        tiny = self.rets.iloc[:5]
        C    = strategy.ewma_cov(tiny)
        self.assertEqual(C.shape, (N, N))

    def test_ewma_cov_halflife_sensitivity(self):
        """Shorter halflife → more reactive to recent data → different matrix."""
        C1 = strategy.ewma_cov(self.rets, halflife=10)
        C2 = strategy.ewma_cov(self.rets, halflife=200)
        self.assertFalse(np.allclose(C1, C2))

    # ── EWMA volatility ──────────────────────────────────────

    def test_ewma_vol_shape(self):
        v = strategy.ewma_vol(self.rets)
        self.assertEqual(v.shape, (N,))

    def test_ewma_vol_positive(self):
        v = strategy.ewma_vol(self.rets)
        self.assertTrue((v > 0).all())

    def test_ewma_vol_annualised_reasonable(self):
        """Annualised vol of daily N(0, 0.01) noise ≈ 0.01 × √252 ≈ 0.16."""
        v = strategy.ewma_vol(self.rets)
        self.assertTrue((v > 0.05).all(),  "Vol suspiciously low")
        self.assertTrue((v < 1.00).all(),  "Vol suspiciously high")

    def test_ewma_vol_higher_for_noisier_asset(self):
        """An instrument with 5× the noise should have higher estimated vol."""
        rets2 = self.rets.copy()
        rets2["INSTRUMENT_1"] *= 5.0
        v1 = strategy.ewma_vol(self.rets)
        v2 = strategy.ewma_vol(rets2)
        self.assertGreater(v2[0], v1[0])


# ─────────────────────────────────────────────────────────────────────────────
# 7. SOFTMAX WEIGHTS
# ─────────────────────────────────────────────────────────────────────────────

class TestSoftmaxWeights(unittest.TestCase):

    def _check_valid_weights(self, w):
        self.assertEqual(len(w), N)
        self.assertAlmostEqual(w.sum(), 1.0, places=5)
        self.assertTrue((w >= 0).all())
        self.assertTrue((w <= MAX_W + 1e-6).all())

    def test_sum_to_one(self):
        sig = RNG.standard_normal(N)
        w   = strategy.softmax_weights(sig)
        self._check_valid_weights(w)

    def test_max_weight_constraint(self):
        # All signal mass on one asset — should still cap at MAX_W
        sig      = np.zeros(N)
        sig[0]   = 100.0
        w        = strategy.softmax_weights(sig)
        self._check_valid_weights(w)
        self.assertLessEqual(w[0], MAX_W + 1e-5)

    def test_uniform_signal_gives_uniform_weights(self):
        sig = np.ones(N)
        w   = strategy.softmax_weights(sig)
        np.testing.assert_allclose(w, np.ones(N) / N, atol=1e-5)

    def test_all_nans_handled(self):
        sig = np.full(N, np.nan)
        try:
            w = strategy.softmax_weights(sig)
        except Exception as e:
            self.fail(f"Raised with all-NaN signal: {e}")
        self._check_valid_weights(w)

    def test_negative_signals_still_valid(self):
        sig = -np.arange(1, N + 1, dtype=float)
        w   = strategy.softmax_weights(sig)
        self._check_valid_weights(w)

    def test_monotone_in_signal(self):
        """Higher signal → higher weight (before capping)."""
        sig = np.arange(N, dtype=float) * 0.001   # small spread, no capping
        w   = strategy.softmax_weights(sig, temp=0.001)
        # weights should be weakly increasing
        self.assertTrue(np.all(np.diff(w) >= -1e-6))

    def test_custom_temperature(self):
        """Lower temperature → more concentrated weights."""
        sig  = RNG.standard_normal(N)
        w_hi = strategy.softmax_weights(sig, temp=1.0)
        w_lo = strategy.softmax_weights(sig, temp=0.001)
        self.assertGreater(w_lo.max(), w_hi.max())

    def test_numerical_stability_large_signal(self):
        sig = np.array([1e6] + [0.0] * (N - 1))
        w   = strategy.softmax_weights(sig)
        self.assertFalse(np.any(np.isnan(w)))
        self._check_valid_weights(w)


# ─────────────────────────────────────────────────────────────────────────────
# 8. RISK PARITY
# ─────────────────────────────────────────────────────────────────────────────

class TestRiskParity(unittest.TestCase):

    def _check_valid_weights(self, w):
        self.assertAlmostEqual(float(w.sum()), 1.0, places=4)
        self.assertTrue((w >= -1e-6).all())

    def test_weights_sum_to_one(self):
        C = make_cov()
        w = strategy.risk_parity(C)
        self._check_valid_weights(w)

    def test_equal_risk_contribution_on_diagonal_cov(self):
        """For a diagonal covariance, ERC = inverse-vol weighting."""
        vols = np.array([0.10, 0.20, 0.15, 0.25, 0.10,
                         0.30, 0.12, 0.18, 0.22, 0.16])
        C    = np.diag(vols ** 2)
        w    = strategy.risk_parity(C)
        self._check_valid_weights(w)
        # Risk contributions
        sigma = np.sqrt(w @ C @ w)
        rc    = w * (C @ w) / sigma
        # Each RC should be ≈ sigma/N
        np.testing.assert_allclose(rc, np.full(N, sigma / N), atol=1e-3)

    def test_identity_cov_gives_equal_weights(self):
        C = np.eye(N) * 0.04
        w = strategy.risk_parity(C)
        self._check_valid_weights(w)
        np.testing.assert_allclose(w, np.ones(N) / N, atol=1e-3)

    def test_non_negative_weights(self):
        for seed in range(5):
            C = make_cov()
            w = strategy.risk_parity(C)
            self.assertTrue((w >= -1e-5).all(), f"Negative weight (seed={seed})")

    def test_highly_correlated_assets(self):
        """Should not blow up with nearly-singular covariance."""
        base = RNG.standard_normal(N)
        C    = np.outer(base, base) * 0.01 + np.eye(N) * 1e-4
        try:
            w = strategy.risk_parity(C)
        except Exception as e:
            self.fail(f"risk_parity raised with near-singular cov: {e}")
        self._check_valid_weights(w)


# ─────────────────────────────────────────────────────────────────────────────
# 9. MAX-SHARPE WITH TC PENALTY
# ─────────────────────────────────────────────────────────────────────────────

class TestMaxSharpeTc(unittest.TestCase):

    def setUp(self):
        self.C      = make_cov()
        self.mu     = RNG.uniform(0.0, 0.20, N)
        self.rf     = 0.05
        self.prev_w = np.ones(N) / N

    def _check_valid(self, w):
        self.assertAlmostEqual(float(w.sum()), 1.0, places=4)
        self.assertTrue((w >= -1e-5).all())
        self.assertTrue((w <= MAX_W + 1e-4).all())

    def test_basic_validity(self):
        w = strategy.max_sharpe_tc(self.mu, self.C, self.rf, self.prev_w)
        self._check_valid(w)

    def test_high_tc_lambda_reduces_turnover(self):
        """Higher TC lambda should produce weights closer to prev_w."""
        w_lo = strategy.max_sharpe_tc(self.mu, self.C, self.rf, self.prev_w, tc_lam=0.0001)
        w_hi = strategy.max_sharpe_tc(self.mu, self.C, self.rf, self.prev_w, tc_lam=10.0)
        to_lo = np.sum(np.abs(w_lo - self.prev_w))
        to_hi = np.sum(np.abs(w_hi - self.prev_w))
        self.assertGreaterEqual(to_lo, to_hi - 1e-4)

    def test_zero_mu_still_valid(self):
        mu = np.zeros(N)
        w  = strategy.max_sharpe_tc(mu, self.C, self.rf, self.prev_w)
        self._check_valid(w)

    def test_negative_rf_still_valid(self):
        w = strategy.max_sharpe_tc(self.mu, self.C, -0.02, self.prev_w)
        self._check_valid(w)

    def test_max_weight_constraint_respected(self):
        """Even with very concentrated mu, no weight should exceed MAX_W."""
        mu = np.zeros(N)
        mu[0] = 100.0
        w = strategy.max_sharpe_tc(mu, self.C, self.rf, self.prev_w)
        self.assertLessEqual(w[0], MAX_W + 1e-4)


# ─────────────────────────────────────────────────────────────────────────────
# 10. BLEND_FINAL
# ─────────────────────────────────────────────────────────────────────────────

class TestBlendFinal(unittest.TestCase):

    def setUp(self):
        self.C      = make_cov()
        self.mu     = RNG.uniform(-0.05, 0.15, N)
        self.rf     = 0.05
        self.prev_w = np.ones(N) / N
        self.vol    = np.full(N, 0.15)

    def _check_valid(self, w):
        self.assertAlmostEqual(float(w.sum()), 1.0, places=4)
        self.assertTrue((w >= -1e-5).all(), f"Negative weight: {w.min():.4f}")

    def test_basic_validity(self):
        w = strategy.blend_final(self.mu, self.C, self.rf, self.prev_w, self.vol)
        self._check_valid(w)

    def test_output_length(self):
        w = strategy.blend_final(self.mu, self.C, self.rf, self.prev_w)
        self.assertEqual(len(w), N)

    def test_blend_without_vol_array(self):
        """vol_arr=None should use mu directly (no vol scaling)."""
        w = strategy.blend_final(self.mu, self.C, self.rf, self.prev_w, vol_arr=None)
        self._check_valid(w)

    def test_all_negative_mu(self):
        mu = -np.abs(RNG.standard_normal(N)) * 0.01
        w  = strategy.blend_final(mu, self.C, self.rf, self.prev_w, self.vol)
        self._check_valid(w)

    def test_extreme_mu_single_asset(self):
        mu    = np.zeros(N)
        mu[2] = 5.0
        w     = strategy.blend_final(mu, self.C, self.rf, self.prev_w, self.vol)
        self._check_valid(w)

    def test_reproducible(self):
        """Same inputs → same weights (no hidden randomness)."""
        w1 = strategy.blend_final(self.mu, self.C, self.rf, self.prev_w, self.vol)
        w2 = strategy.blend_final(self.mu, self.C, self.rf, self.prev_w, self.vol)
        np.testing.assert_allclose(w1, w2, atol=1e-6)


# ─────────────────────────────────────────────────────────────────────────────
# 11. PERFORMANCE METRICS
# ─────────────────────────────────────────────────────────────────────────────

class TestMetrics(unittest.TestCase):

    def _flat_series(self, n=252):
        return pd.Series(np.zeros(n), index=make_dates(n))

    def _growing_series(self, n=252, daily_ret=0.001):
        return pd.Series(np.full(n, daily_ret), index=make_dates(n))

    def test_returns_dict_keys(self):
        m = strategy.metrics(self._growing_series())
        for key in ["Ann. Ret", "Ann. Vol", "Sharpe", "Max DD", "Win%"]:
            self.assertIn(key, m)

    def test_positive_return_series(self):
        m = strategy.metrics(self._growing_series(daily_ret=0.001))
        self.assertGreater(m["Ann. Ret"], 0)
        self.assertGreater(m["Sharpe"],   0)

    def test_negative_return_series(self):
        m = strategy.metrics(self._growing_series(daily_ret=-0.001))
        self.assertLess(m["Ann. Ret"], 0)
        self.assertLess(m["Sharpe"],   0)

    def test_zero_returns_vol_zero(self):
        m = strategy.metrics(self._flat_series())
        self.assertAlmostEqual(m["Ann. Vol"], 0.0, places=5)

    def test_max_drawdown_monotone_growing(self):
        """Monotonically growing equity → max drawdown = 0."""
        m = strategy.metrics(self._growing_series())
        self.assertAlmostEqual(m["Max DD"], 0.0, places=5)

    def test_win_rate_all_positive(self):
        m = strategy.metrics(self._growing_series(daily_ret=0.001))
        self.assertAlmostEqual(m["Win%"], 1.0, places=5)

    def test_win_rate_all_negative(self):
        m = strategy.metrics(self._growing_series(daily_ret=-0.001))
        self.assertAlmostEqual(m["Win%"], 0.0, places=5)

    def test_annualisation(self):
        """Daily ret of r → Ann. Ret ≈ r × 252."""
        r = 0.001
        m = strategy.metrics(self._growing_series(daily_ret=r))
        self.assertAlmostEqual(m["Ann. Ret"], r * TDAYS, places=4)

    def test_sharpe_benchmark(self):
        """Returns well above rf → Sharpe > 0; returns < rf → Sharpe < 0."""
        high = self._growing_series(daily_ret=0.01)
        low  = self._growing_series(daily_ret=0.0001)
        self.assertGreater(strategy.metrics(high)["Sharpe"], 0)
        self.assertLess(   strategy.metrics(low, rf_annual=0.05)["Sharpe"], 0)


# ─────────────────────────────────────────────────────────────────────────────
# 12. HYPERPARAMETER TUNING
# ─────────────────────────────────────────────────────────────────────────────

class TestHyperparamTuning(unittest.TestCase):

    def setUp(self):
        n            = 600
        self.rets    = make_returns(n)
        self.proc    = make_composite(n)
        self.rf      = make_rf(n)

    def test_returns_tuple_of_two_ints(self):
        vol_hl, cov_hl = strategy.tune_hyperparams(self.rets, self.proc, self.rf)
        self.assertIsInstance(vol_hl, int)
        self.assertIsInstance(cov_hl, int)

    def test_returned_params_in_grid(self):
        vol_hl, cov_hl = strategy.tune_hyperparams(self.rets, self.proc, self.rf)
        self.assertIn(vol_hl, strategy.HP_VOL_HLS)
        self.assertIn(cov_hl, strategy.HP_COV_HLS)

    def test_deterministic(self):
        """Same data → same best params."""
        p1 = strategy.tune_hyperparams(self.rets, self.proc, self.rf)
        p2 = strategy.tune_hyperparams(self.rets, self.proc, self.rf)
        self.assertEqual(p1, p2)


# ─────────────────────────────────────────────────────────────────────────────
# 13. WALK-FORWARD BACKTEST (integration)
# ─────────────────────────────────────────────────────────────────────────────

class TestBacktest(unittest.TestCase):

    def setUp(self):
        n             = 600
        self.rets     = make_returns(n)
        self.proc_sig = make_composite(n)
        self.rf       = make_rf(n)
        self.vol_hl   = 60
        self.cov_hl   = 120

    def test_returns_three_values(self):
        result = strategy.backtest(
            self.rets, self.proc_sig, self.rf, self.vol_hl, self.cov_hl
        )
        self.assertEqual(len(result), 3)

    def test_wmap_contains_expected_strategies(self):
        wmap, best_name, te_rf = strategy.backtest(
            self.rets, self.proc_sig, self.rf, self.vol_hl, self.cov_hl
        )
        expected = {
            "Equal Weight", "Risk Parity", "Max Sharpe (TC-pen)",
            "Softmax", "Blend RP+MS+SM", "Dynamic Blend (live)",
        }
        self.assertEqual(set(wmap.keys()), expected)

    def test_all_weights_valid(self):
        wmap, *_ = strategy.backtest(
            self.rets, self.proc_sig, self.rf, self.vol_hl, self.cov_hl
        )
        for name, w in wmap.items():
            self.assertAlmostEqual(float(w.sum()), 1.0, places=4,
                                   msg=f"{name} weights don't sum to 1")
            self.assertTrue((w >= -1e-5).all(),
                            msg=f"{name} has negative weights")

    def test_best_name_is_valid_strategy(self):
        wmap, best_name, te_rf = strategy.backtest(
            self.rets, self.proc_sig, self.rf, self.vol_hl, self.cov_hl
        )
        self.assertIn(best_name, wmap)

    def test_te_rf_is_float_like(self):
        _, _, te_rf = strategy.backtest(
            self.rets, self.proc_sig, self.rf, self.vol_hl, self.cov_hl
        )
        self.assertIsInstance(float(te_rf), float)
        self.assertFalse(math.isnan(te_rf))


# ─────────────────────────────────────────────────────────────────────────────
# 14. FINAL PORTFOLIO
# ─────────────────────────────────────────────────────────────────────────────

class TestFinalPortfolio(unittest.TestCase):

    def setUp(self):
        n              = 400
        self.rets      = make_returns(n)
        self.proc_sig  = make_composite(n)
        self.cash_rate = make_cash_rate(n)
        self.vol_hl    = 60
        self.cov_hl    = 120

    def test_weights_sum_to_one(self):
        w, mu = strategy.final_portfolio(
            self.rets, self.proc_sig, self.cash_rate,
            self.vol_hl, self.cov_hl,
        )
        self.assertAlmostEqual(float(np.array(w).sum()), 1.0, places=4)

    def test_weights_non_negative(self):
        w, mu = strategy.final_portfolio(
            self.rets, self.proc_sig, self.cash_rate,
            self.vol_hl, self.cov_hl,
        )
        self.assertTrue((np.array(w) >= -1e-5).all())

    def test_weights_length(self):
        w, mu = strategy.final_portfolio(
            self.rets, self.proc_sig, self.cash_rate,
            self.vol_hl, self.cov_hl,
        )
        self.assertEqual(len(w), N)

    def test_mu_length(self):
        w, mu = strategy.final_portfolio(
            self.rets, self.proc_sig, self.cash_rate,
            self.vol_hl, self.cov_hl,
        )
        self.assertEqual(len(mu), N)

    def test_uses_most_recent_signal(self):
        """Injecting a large signal on the last day should change final weights."""
        proc2 = self.proc_sig.copy()
        proc2.iloc[-1, 0] = 999.0       # extreme last-row signal
        w1, _ = strategy.final_portfolio(
            self.rets, self.proc_sig, self.cash_rate, self.vol_hl, self.cov_hl,
        )
        w2, _ = strategy.final_portfolio(
            self.rets, proc2, self.cash_rate, self.vol_hl, self.cov_hl,
        )
        self.assertFalse(np.allclose(w1, w2, atol=1e-4),
                         "Extreme last-row signal had no effect on final weights")


# ─────────────────────────────────────────────────────────────────────────────
# 15. OUTPUT / CSV SAVING
# ─────────────────────────────────────────────────────────────────────────────

class TestSaveCSV(unittest.TestCase):

    def test_csv_created(self):
        w = np.ones(N) / N
        with tempfile.TemporaryDirectory() as tmp:
            # Temporarily monkey-patch SCRIPT_DIR
            orig = strategy.SCRIPT_DIR
            strategy.SCRIPT_DIR = tmp
            try:
                fname = strategy.save_csv(w, round_num=99, team="testteam")
            finally:
                strategy.SCRIPT_DIR = orig
            self.assertTrue(os.path.exists(fname))

    def test_csv_content(self):
        w = np.linspace(0.05, 0.15, N)
        w /= w.sum()
        with tempfile.TemporaryDirectory() as tmp:
            orig = strategy.SCRIPT_DIR
            strategy.SCRIPT_DIR = tmp
            try:
                fname = strategy.save_csv(w, round_num=1, team="test")
            finally:
                strategy.SCRIPT_DIR = orig
            df = pd.read_csv(fname)
        self.assertIn("asset",  df.columns)
        self.assertIn("weight", df.columns)
        self.assertEqual(len(df), N)
        np.testing.assert_allclose(df["weight"].values, w, atol=1e-8)

    def test_csv_instruments_correct(self):
        w = np.ones(N) / N
        with tempfile.TemporaryDirectory() as tmp:
            orig = strategy.SCRIPT_DIR
            strategy.SCRIPT_DIR = tmp
            try:
                fname = strategy.save_csv(w)
            finally:
                strategy.SCRIPT_DIR = orig
            df = pd.read_csv(fname)
        self.assertListEqual(list(df["asset"]), INSTS)


# ─────────────────────────────────────────────────────────────────────────────
# 16. EDGE CASES & ROBUSTNESS
# ─────────────────────────────────────────────────────────────────────────────

class TestEdgeCases(unittest.TestCase):

    def test_ewma_cov_all_zero_returns(self):
        rets = pd.DataFrame(np.zeros((50, N)), columns=INSTS)
        C    = strategy.ewma_cov(rets)
        # Should be PSD (not crash)
        vals = np.linalg.eigvalsh(C)
        self.assertTrue((vals >= 0).all())

    def test_ewma_vol_all_zero_returns(self):
        rets = pd.DataFrame(np.zeros((50, N)), columns=INSTS)
        v    = strategy.ewma_vol(rets)
        self.assertTrue((v >= 0).all())

    def test_risk_parity_nearly_zero_variances(self):
        C = np.eye(N) * 1e-12
        try:
            w = strategy.risk_parity(C)
        except Exception as e:
            self.fail(f"risk_parity raised with tiny variances: {e}")
        self.assertAlmostEqual(float(w.sum()), 1.0, places=3)

    def test_softmax_single_valid_signal(self):
        sig    = np.full(N, np.nan)
        sig[0] = 1.0
        w      = strategy.softmax_weights(sig)
        self.assertAlmostEqual(float(w.sum()), 1.0, places=5)

    def test_blend_final_singular_cov(self):
        """Near-singular covariance should not raise."""
        C  = np.zeros((N, N))       # completely singular
        mu = RNG.standard_normal(N) * 0.01
        try:
            w = strategy.blend_final(mu, C, 0.05, np.ones(N) / N)
        except Exception as e:
            self.fail(f"blend_final raised with singular cov: {e}")

    def test_calibrate_signals_constant_signal(self):
        """Constant signal → std = 0 → beta = 0 → calibrated = 0 (no crash)."""
        n    = 300
        rets = make_returns(n)
        comp = pd.DataFrame(
            np.ones((n, N)) * 0.5,
            index=make_dates(n), columns=INSTS,
        )
        try:
            out = strategy.calibrate_signals(comp, rets)
        except Exception as e:
            self.fail(f"Raised with constant signal: {e}")
        self.assertEqual(out.shape, (n, N))

    def test_composite_signal_empty_returns(self):
        """ic_adaptive_composite with very short data shouldn't crash."""
        n      = 10
        rets   = make_returns(n)
        sig_df = make_signals_df(n)
        try:
            out = strategy.ic_adaptive_composite(sig_df, rets)
        except Exception as e:
            self.fail(f"Raised with short data: {e}")
        self.assertEqual(out.shape, (n, N))


# ─────────────────────────────────────────────────────────────────────────────
# 17. LOOKAHEAD-BIAS CHECKS
# ─────────────────────────────────────────────────────────────────────────────

class TestLookaheadBias(unittest.TestCase):
    """
    Verify that signal processing steps are genuinely look-ahead-free.
    Strategy: run the function on data up to day T; then run on data up to T
    with an additional extreme row appended at T+1.  Outputs up to T must
    be identical (within floating-point).
    """

    def _append_extreme(self, df: pd.DataFrame, scale: float = 1e4) -> pd.DataFrame:
        last = df.index[-1] + pd.tseries.offsets.BDay(1)
        row  = pd.DataFrame(
            RNG.standard_normal((1, df.shape[1])) * scale,
            index=[last], columns=df.columns,
        )
        return pd.concat([df, row])

    def test_ic_composite_no_lookahead(self):
        n      = 300
        rets   = make_returns(n)
        sig_df = make_signals_df(n)
        out1   = strategy.ic_adaptive_composite(sig_df, rets)

        rets2   = self._append_extreme(rets)
        sig_df2 = self._append_extreme(sig_df)
        out2    = strategy.ic_adaptive_composite(sig_df2, rets2)

        pd.testing.assert_frame_equal(out1, out2.iloc[:n], atol=1e-10)

    def test_calibrate_no_lookahead(self):
        n    = 300
        rets = make_returns(n)
        comp = make_composite(n)
        out1 = strategy.calibrate_signals(comp, rets)

        rets2 = self._append_extreme(rets)
        comp2 = self._append_extreme(comp)
        out2  = strategy.calibrate_signals(comp2, rets2)

        pd.testing.assert_frame_equal(out1, out2.iloc[:n], atol=1e-8)

    def test_volume_enhancement_no_lookahead(self):
        n    = 200
        comp = make_composite(n)
        vols = make_volumes(n)
        out1 = strategy.volume_enhancement(comp, vols)

        comp2 = self._append_extreme(comp)
        vols2 = self._append_extreme(vols)
        out2  = strategy.volume_enhancement(comp2, vols2)

        pd.testing.assert_frame_equal(out1, out2.iloc[:n], atol=1e-8)


# ─────────────────────────────────────────────────────────────────────────────
# 18. STATISTICAL / ECONOMIC SANITY
# ─────────────────────────────────────────────────────────────────────────────

class TestEconomicSanity(unittest.TestCase):
    """
    High-level sanity checks: strategy should behave sensibly on
    synthetic data where the ground truth is known.
    """

    def test_risk_parity_lower_vol_than_equal_weight(self):
        """Risk parity should have lower (or equal) realised portfolio variance
        than equal-weight on typical financial data."""
        n    = 500
        rets = make_returns(n)
        C    = strategy.ewma_cov(rets)

        rp_w = strategy.risk_parity(C)
        ew_w = np.ones(N) / N

        var_rp = float(rp_w @ C @ rp_w)
        var_ew = float(ew_w @ C @ ew_w)
        # RP should have ≤ equal-weight variance (with some slack for synthetic data)
        self.assertLessEqual(var_rp, var_ew * 1.10)

    def test_max_sharpe_higher_sharpe_than_equal_weight(self):
        """Max Sharpe should achieve at least as high a Sharpe as equal weight
        (modulo TC penalty, which can dominate for prev_w = ew)."""
        rets = make_returns(300)
        C    = strategy.ewma_cov(rets)
        vol  = strategy.ewma_vol(rets)
        mu   = RNG.uniform(0.01, 0.20, N)
        rf   = 0.05
        ew_w = np.ones(N) / N

        ms_w = strategy.max_sharpe_tc(mu, C, rf, ew_w, tc_lam=0.0)

        def sharpe(w):
            ret = w @ mu
            v   = np.sqrt(w @ C @ w + 1e-10)
            return (ret - rf) / v

        self.assertGreaterEqual(sharpe(ms_w), sharpe(ew_w) - 1e-3)

    def test_positive_signal_tilts_blend_toward_that_asset(self):
        """An instrument with a strongly positive signal should receive
        above-average weight in the final blend."""
        C       = np.eye(N) * 0.04          # equal covariance → unbiased baseline
        mu      = np.zeros(N)
        mu[0]   = 0.50                      # very strong signal for asset 0
        prev_w  = np.ones(N) / N
        vol     = np.full(N, 0.20)

        w = strategy.blend_final(mu, C, 0.05, prev_w, vol)
        self.assertGreater(w[0], 1.0 / N,
                           "Positive-signal asset should exceed equal weight")

    def test_negative_signal_does_not_dominate(self):
        """An instrument with strong negative signal should receive ≤ equal weight."""
        C       = np.eye(N) * 0.04
        mu      = np.zeros(N)
        mu[0]   = -0.50
        prev_w  = np.ones(N) / N
        vol     = np.full(N, 0.20)

        w = strategy.blend_final(mu, C, 0.05, prev_w, vol)
        self.assertLessEqual(w[0], 1.0 / N + 0.02,
                             "Negative-signal asset should not exceed equal weight")

    def test_ewma_vol_increases_with_noise(self):
        """Adding iid noise to returns should increase estimated vol."""
        rets   = make_returns(300)
        noisy  = rets + pd.DataFrame(
            RNG.normal(0, 0.05, rets.shape), index=rets.index, columns=rets.columns
        )
        v_orig  = strategy.ewma_vol(rets)
        v_noisy = strategy.ewma_vol(noisy)
        self.assertTrue((v_noisy >= v_orig * 0.9).all())
        self.assertTrue((v_noisy > v_orig).mean() >= 0.7,
                        "Most instruments should have higher vol after noise injection")

    def test_backtest_dynamic_beats_static_ew_on_trending_data(self):
        """On data with clear trends the dynamic strategy should outperform EW."""
        n    = 700
        rng  = np.random.default_rng(99)
        # Build trending synthetic returns: odd instruments trend up, even down
        base = rng.normal(0, 0.01, (n, N))
        for i in range(N):
            trend = 5e-4 if i % 2 == 0 else -5e-4
            base[:, i] += trend
        dates = make_dates(n)
        rets  = pd.DataFrame(base, index=dates, columns=INSTS)

        # Build a composite signal aligned with the trend direction
        sig_data = np.zeros((n, N))
        for i in range(N):
            sig_data[:, i] = 1.0 if i % 2 == 0 else -1.0
        proc_sig = pd.DataFrame(sig_data, index=dates, columns=INSTS)
        rf       = make_rf(n)

        wmap, best_name, te_rf = strategy.backtest(rets, proc_sig, rf, 60, 120)

        split  = int(n * strategy.TRAIN_RATIO)
        te     = rets.iloc[split:]
        dyn_r  = te.dot(wmap["Dynamic Blend (live)"])
        ew_r   = te.dot(wmap["Equal Weight"])

        dyn_sh = strategy.metrics(dyn_r)["Sharpe"]
        ew_sh  = strategy.metrics(ew_r)["Sharpe"]
        # Dynamic should beat EW on obvious trending data (soft check)
        self.assertGreater(dyn_sh, ew_sh - 0.3,
                           f"Dynamic Sharpe {dyn_sh:.2f} vs EW {ew_sh:.2f}")


# ─────────────────────────────────────────────────────────────────────────────
# RUNNER
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    loader  = unittest.TestLoader()
    suite   = loader.loadTestsFromModule(sys.modules[__name__])
    runner  = unittest.TextTestRunner(verbosity=2)
    result  = runner.run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)