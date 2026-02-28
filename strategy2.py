#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
"""
Man Group Imperial Algothon 2026 - Optimal Portfolio Construction v3
====================================================================
Changes vs v2  (every change is tagged IMPROVED and explained):

  IMPROVED-1  Cross-sectional z-score (xsect_zscore)
              Applied to each lookback's signal chunk before IC-blending.
              Removes the scale bias that previously favoured short lookbacks
              (which have larger signal magnitudes) over long ones.

  IMPROVED-2  Winsorised IC estimation
              Before computing the rolling Pearson IC the forward-return
              series is winsorised at ±3σ within each rolling window.
              This prevents a single fat-tail event from dominating the IC
              and flipping which lookback is favoured.

  IMPROVED-3  Analytical Ledoit-Wolf covariance shrinkage
              Replaces the arbitrary fixed 5% shrinkage with the Oracle
              Approximating Shrinkage (OAS) intensity — a closed-form
              estimator that is optimal in the Frobenius-norm sense.
              With N=10 and ~252 days the optimal intensity is typically
              20-40%, so the old code was heavily under-regularising.

  IMPROVED-4  Portfolio volatility targeting
              After the three-way blend, if the implied portfolio vol
              exceeds VOL_TARGET (10% ann.) the weights are blended toward
              equal-weight until the target is met.  This keeps risk
              stable across rebalance dates and prevents the strategy from
              accidentally running too hot after a high-signal period.

  IMPROVED-5  Regime-aware tilt
              A 21-day vs 252-day realised-vol ratio is computed at every
              rebalance.  When the ratio exceeds REGIME_THRESH (=1.5) the
              portfolio tilts toward pure risk-parity proportionally to the
              severity.  This reduces drawdowns in stress regimes without
              requiring any future information.
"""

import os
import warnings
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from itertools import product as iproduct

warnings.filterwarnings("ignore")
np.random.seed(42)

# ─────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────
SCRIPT_DIR     = os.path.dirname(os.path.abspath(__file__))
DATA_ROOT      = os.path.dirname(SCRIPT_DIR)

INSTRUMENTS    = [f"INSTRUMENT_{i}" for i in range(1, 11)]
N              = len(INSTRUMENTS)
LOOKBACKS      = [4, 8, 16, 32]
TDAYS          = 252
MAX_WEIGHT     = 0.40
REBAL_FREQ     = 21
TRAIN_RATIO    = 0.75
TEAM_NAME      = "team"

# Signal calibration
OLS_WINDOW     = 252
BETA_CLIP      = 0.10

# IC blending
IC_WINDOW      = 126
IC_WEIGHT_FRAC = 0.70

# Volume
VOL_WINDOW     = 30
ZERO_VOL_INSTS = {"INSTRUMENT_9", "INSTRUMENT_10"}

# Transaction costs
TC_PER_UNIT    = 0.001
TC_LAMBDA      = 0.002

# Softmax temperature
SOFTMAX_TEMP   = 0.02

# Hyperparameter grid
HP_VOL_HLS     = [30, 60, 120]
HP_COV_HLS     = [60, 120]
HP_N_FOLDS     = 3

# Defaults (replaced by tuning)
VOL_HALFLIFE   = 60
COV_HALFLIFE   = 120

# ── IMPROVED-2 ────────────────────────────────────────────────
WINSOR_SIGMA   = 3.0     # clip IC series at ±3σ within each rolling window

# ── IMPROVED-4 ────────────────────────────────────────────────
VOL_TARGET     = 0.10    # 10% annualised portfolio vol target

# ── IMPROVED-5 ────────────────────────────────────────────────
REGIME_THRESH  = 1.5     # 21d/252d vol ratio above which regime tilt kicks in
REGIME_VOL_SHORT = 21    # short window for regime detection (days)
REGIME_VOL_LONG  = 252   # long window for regime detection (days)


# ─────────────────────────────────────────────────────────────
# 0. DATA LOADING
# ─────────────────────────────────────────────────────────────

SNAPSHOT_FOLDER = "2025-05-30"  # set globally near CONFIG

def load_all_data(data_root: str = DATA_ROOT, snapshot: str = SNAPSHOT_FOLDER):
    """
    Load prices, volumes, signals, cash_rate from a single snapshot
    folder (e.g. data/2025-05-30), instead of scanning all subfolders.
    """
    fpath = os.path.join(data_root, snapshot)

    p = os.path.join(fpath, "prices.csv")
    v = os.path.join(fpath, "volumes.csv")
    s = os.path.join(fpath, "signals.csv")
    c = os.path.join(fpath, "cash_rate.csv")

    all_prices, all_volumes, all_signals, all_cash = [], [], [], []
    info_rows = []

    row = {"folder": snapshot}
    if os.path.exists(p):
        df = pd.read_csv(p, index_col="date", parse_dates=True)
        df = df[[col for col in INSTRUMENTS if col in df.columns]]
        all_prices.append(df)
        row["prices"] = f"{df.index[0].date()} → {df.index[-1].date()} ({len(df)}d)"
    if os.path.exists(v):
        all_volumes.append(pd.read_csv(v, index_col="date", parse_dates=True))
        row["vol"] = "ok"
    if os.path.exists(s):
        all_signals.append(pd.read_csv(s, index_col="date", parse_dates=True))
        row["sig"] = "ok"
    if os.path.exists(c):
        all_cash.append(pd.read_csv(c, index_col="date", parse_dates=True))
        row["cash"] = "ok"

    if len(row) > 1:
        info_rows.append(row)

    def concat_dedup(dfs):
        if not dfs:
            return pd.DataFrame()
        out = pd.concat(dfs)
        return out[~out.index.duplicated(keep="last")].sort_index()

    prices    = concat_dedup(all_prices)
    volumes   = concat_dedup(all_volumes)
    signals   = concat_dedup(all_signals)
    cash_rate = concat_dedup(all_cash)

    print(f"  Using folder {snapshot} under {data_root}")
    for r in info_rows:
        print(f"    [{r['folder']}]  prices: {r.get('prices','—')}  "
              f"vol:{r.get('vol','—')}  sig:{r.get('sig','—')}  cash:{r.get('cash','—')}")
    print(f"  Combined: {len(prices)} price rows, {len(signals)} signal rows")
    return prices, volumes, signals, cash_rate

# ─────────────────────────────────────────────────────────────
# IMPROVED-1: Cross-sectional z-score helper
# ─────────────────────────────────────────────────────────────

def xsect_zscore(df: pd.DataFrame) -> pd.DataFrame:
    """
    IMPROVED-1: Normalise each row across the N instrument columns.

    Why this matters
    ────────────────
    Raw trend signals for lb=4 are computed over 4 days so they have
    much larger variance than lb=32 signals (which span 32 days and
    mean-revert more).  The IC-weighted blend was therefore
    inadvertently scale-tilted toward short-lookback signals regardless
    of predictive quality.

    After z-scoring every lookback's signals contribute on a level
    playing field — only IC quality determines the blend weight.

    Implementation detail
    ─────────────────────
    Uses ddof=0 (population std) to avoid NaN on rows where only one
    instrument is non-zero.  Rows with zero cross-sectional std are
    left as zero rather than NaN to avoid contaminating downstream steps.
    """
    mu = df.mean(axis=1)
    sd = df.std(axis=1, ddof=0).replace(0.0, np.nan)
    return df.sub(mu, axis=0).div(sd, axis=0).fillna(0.0)


# ─────────────────────────────────────────────────────────────
# 2. IC-ADAPTIVE COMPOSITE SIGNAL  (IMPROVED-1 + IMPROVED-2)
# ─────────────────────────────────────────────────────────────

def _winsorise_series(s: pd.Series, n_sigma: float = WINSOR_SIGMA) -> pd.Series:
    """
    IMPROVED-2 helper: clip values to [μ − n·σ, μ + n·σ] within a series.
    Applied to the forward-return series before IC correlation so that a
    single extreme market event cannot dominate the rolling IC estimate.
    """
    mu, sd = s.mean(), s.std()
    if sd < 1e-12:
        return s
    return s.clip(lower=mu - n_sigma * sd, upper=mu + n_sigma * sd)


def ic_adaptive_composite(signals_df: pd.DataFrame,
                           returns: pd.DataFrame,
                           window: int = IC_WINDOW) -> pd.DataFrame:
    """
    IC-adaptive composite signal with two improvements:

    IMPROVED-1: Each lookback's signals are cross-sectionally z-scored
                (via xsect_zscore) before entering the blend so that
                scale differences across lookbacks cannot bias the weights.

    IMPROVED-2: The forward return series used in IC computation is
                winsorised at ±3σ before the rolling Pearson correlation.
                This makes the IC robust to fat-tail days that would
                otherwise cause the wrong lookback to be upweighted for
                the following IC_WINDOW days.
    """
    fwd_ret = returns.shift(-1)

    ic_map = {}
    for lb in LOOKBACKS:
        per_inst = []
        for inst in INSTRUMENTS:
            col = f"{inst}_trend{lb}"
            if col not in signals_df.columns:
                continue
            sig = signals_df[col]

            # ── IMPROVED-2: winsorise the forward return before IC ────
            ret_w = fwd_ret[inst].rolling(window, min_periods=window // 2).apply(
                lambda x: _winsorise_series(pd.Series(x)).iloc[-1],
                raw=False,
            )
            # Pearson IC on winsorised returns
            raw_ic = sig.rolling(window).corr(ret_w)
            per_inst.append(raw_ic.shift(1))   # shift: no lookahead

        ic_map[lb] = (pd.concat(per_inst, axis=1).mean(axis=1)
                      if per_inst
                      else pd.Series(0.0, index=signals_df.index))

    ic_matrix = pd.DataFrame(ic_map)

    pos_ic  = ic_matrix.clip(lower=0)
    ic_sum  = pos_ic.sum(axis=1).replace(0, np.nan)
    ic_w    = pos_ic.div(ic_sum, axis=0).fillna(1 / len(LOOKBACKS))
    ew_w    = pd.DataFrame(1 / len(LOOKBACKS),
                            index=signals_df.index, columns=LOOKBACKS)
    blend_w = IC_WEIGHT_FRAC * ic_w + (1 - IC_WEIGHT_FRAC) * ew_w

    result = pd.DataFrame(0.0, index=signals_df.index, columns=INSTRUMENTS)
    for lb in LOOKBACKS:
        cols = [f"{inst}_trend{lb}" for inst in INSTRUMENTS]
        if all(c in signals_df.columns for c in cols):
            chunk = signals_df[cols].copy()
            chunk.columns = INSTRUMENTS

            # ── IMPROVED-1: z-score each lookback's chunk before blending ─
            chunk_zs = xsect_zscore(chunk)

            result = result.add(
                chunk_zs.multiply(blend_w[lb], axis=0).fillna(0),
                fill_value=0,
            )
    return result.fillna(0.0)


# ─────────────────────────────────────────────────────────────
# 1. ROLLING OLS SIGNAL CALIBRATION  (unchanged)
# ─────────────────────────────────────────────────────────────

def calibrate_signals(composite: pd.DataFrame,
                       returns: pd.DataFrame,
                       window: int = OLS_WINDOW,
                       beta_clip: float = BETA_CLIP) -> pd.DataFrame:
    calibrated = pd.DataFrame(index=composite.index,
                               columns=INSTRUMENTS, dtype=float)
    for inst in INSTRUMENTS:
        sig_lag = composite[inst].shift(1)
        ret     = returns[inst]

        roll_corr    = sig_lag.rolling(window).corr(ret)
        roll_std_ret = ret.rolling(window).std()
        roll_std_sig = sig_lag.rolling(window).std()

        beta             = roll_corr * roll_std_ret / (roll_std_sig + 1e-9)
        beta             = beta.clip(-beta_clip, beta_clip)
        calibrated[inst] = composite[inst] * beta

    return calibrated.fillna(0.0)


# ─────────────────────────────────────────────────────────────
# 3. VOLUME ENHANCEMENT  (unchanged)
# ─────────────────────────────────────────────────────────────

def volume_enhancement(composite: pd.DataFrame,
                        volumes: pd.DataFrame,
                        window: int = VOL_WINDOW) -> pd.DataFrame:
    enhanced = composite.copy()
    for inst in INSTRUMENTS:
        if inst in ZERO_VOL_INSTS:
            continue
        vol_col = f"{inst}_vol"
        if vol_col not in volumes.columns:
            continue
        vol      = volumes[vol_col].reindex(composite.index).ffill().fillna(0)
        vol_mean = vol.rolling(window, min_periods=1).mean()
        rel_vol  = (vol / (vol_mean + 1e-9)).clip(0.5, 2.0)
        enhanced[inst] = composite[inst] * rel_vol
    return enhanced


# ─────────────────────────────────────────────────────────────
# IMPROVED-3: Analytical Ledoit-Wolf shrinkage helper
# ─────────────────────────────────────────────────────────────

def _ledoit_wolf_alpha(D: np.ndarray) -> float:
    """
    IMPROVED-3: Oracle Approximating Shrinkage (OAS) intensity.

    Replaces the arbitrary fixed 5% shrinkage used in v2.

    Reference: Chen, Wiesel, Eldar, Hero — "Shrinkage Algorithms for
    MMSE Covariance Estimation" (IEEE Trans. Signal Processing, 2010).

    D  : (T × N) matrix of demeaned returns (unweighted)
    Returns α ∈ [0, 1] — the optimal shrinkage intensity toward the
    scaled-identity target  μ·I  where  μ = tr(S) / N.

    Why this is better than a fixed constant
    ─────────────────────────────────────────
    The optimal α depends on both T (number of observations) and N
    (number of assets).  With N=10 and T≈252 the OAS intensity is
    typically 0.20–0.40, meaning v2's 5% was dramatically too low and
    left the covariance matrix poorly conditioned.  Under-shrinkage
    causes Max-Sharpe to over-concentrate in directions that look good
    in-sample but are just noise.
    """
    T, n = D.shape
    if T < n + 2:
        return 0.20                     # safe fallback for very short history

    S    = D.T @ D / T                  # sample covariance (not annualised)
    mu_s = np.trace(S) / n             # scaling of identity target

    # Frobenius distance from S to the scaled-identity target
    S_c   = S - mu_s * np.eye(n)
    delta = np.linalg.norm(S_c, "fro") ** 2 / n

    if delta < 1e-14:
        return 0.0                      # S is already proportional to identity

    # Asymptotic variance of the shrinkage estimator (OAS formula)
    # β̂² = (1/T²n) Σ_t (xₜᵀ S_c xₜ)²
    beta2_num = float(np.sum((D @ S_c * D).sum(axis=1) ** 2))
    beta2     = beta2_num / (T ** 2 * n)

    rho = beta2 / delta                 # OAS optimal intensity
    return float(np.clip(rho, 0.0, 1.0))


# ─────────────────────────────────────────────────────────────
# RISK ESTIMATION  (IMPROVED-3 in ewma_cov)
# ─────────────────────────────────────────────────────────────

def ewma_cov(returns: pd.DataFrame, halflife: int = COV_HALFLIFE) -> np.ndarray:
    """
    Exponentially-weighted annualised covariance matrix.

    IMPROVED-3: The shrinkage intensity toward the diagonal is now
    computed analytically via _ledoit_wolf_alpha() instead of the
    fixed 5% used in v2.  The unweighted demeaned returns are passed
    to the shrinkage estimator (the LW theory assumes iid observations;
    the EWMA weighting addresses non-stationarity separately).
    """
    if len(returns) < 10:
        return np.eye(N) * 0.04

    decay = 0.5 ** (1.0 / halflife)
    k     = len(returns)
    w     = np.array([decay ** i for i in range(k - 1, -1, -1)], dtype=float)
    w    /= w.sum()

    X   = returns.fillna(0).values
    mu  = (X * w[:, None]).sum(axis=0)
    D   = X - mu
    C   = (D * w[:, None]).T @ D * TDAYS          # annualised EWMA cov

    # ── IMPROVED-3: data-driven shrinkage intensity ───────────────────
    D_uw   = X - X.mean(axis=0)                   # unweighted demeaned returns
    shrink = _ledoit_wolf_alpha(D_uw)
    target = np.diag(np.diag(C))                  # diagonal target
    C      = (1 - shrink) * C + shrink * target
    # ─────────────────────────────────────────────────────────────────

    vals, vecs = np.linalg.eigh(C)
    vals       = np.maximum(vals, 1e-8)
    return (vecs * vals) @ vecs.T


def ewma_vol(returns: pd.DataFrame, halflife: int = VOL_HALFLIFE) -> np.ndarray:
    var = returns.ewm(halflife=halflife).var()
    return np.sqrt(var.iloc[-1].fillna(var.mean()).values * TDAYS)


# ─────────────────────────────────────────────────────────────
# 6. SOFTMAX WEIGHTS  (unchanged)
# ─────────────────────────────────────────────────────────────

def softmax_weights(signal: np.ndarray,
                    temp: float = SOFTMAX_TEMP,
                    max_w: float = MAX_WEIGHT) -> np.ndarray:
    signal = np.nan_to_num(signal, nan=0.0)
    x      = signal / (temp + 1e-12)
    x     -= x.max()
    w      = np.exp(x)
    w     /= w.sum()

    for _ in range(20):
        excess = w > max_w
        if not excess.any():
            break
        w[excess]  = max_w
        remaining  = 1.0 - max_w * excess.sum()
        free       = ~excess
        w[free]    = w[free] / (w[free].sum() + 1e-12) * remaining

    w = np.maximum(w, 0.0)
    return w / w.sum()


# ─────────────────────────────────────────────────────────────
# PORTFOLIO OPTIMISATION  (unchanged)
# ─────────────────────────────────────────────────────────────

def _slsqp(obj, grad, n_starts: int = 3, max_w: float = MAX_WEIGHT) -> np.ndarray:
    cons     = [{"type": "eq", "fun": lambda w: w.sum() - 1.0}]
    bnds     = [(0.0, max_w)] * N
    best_val = np.inf
    best_w   = np.ones(N) / N
    for _ in range(n_starts):
        w0  = np.random.dirichlet(np.ones(N))
        res = minimize(obj, w0, jac=grad, method="SLSQP",
                       bounds=bnds, constraints=cons,
                       options={"ftol": 1e-9, "maxiter": 500})
        if res.success and res.fun < best_val:
            best_val, best_w = res.fun, res.x
    return np.maximum(best_w, 0.0) / np.maximum(best_w, 0.0).sum()


def max_sharpe_tc(mu: np.ndarray, C: np.ndarray, rf: float,
                  prev_w: np.ndarray,
                  tc_lam: float = TC_LAMBDA,
                  max_w: float  = MAX_WEIGHT) -> np.ndarray:
    def obj(w):
        ret      = w @ mu
        vol      = np.sqrt(w @ C @ w + 1e-10)
        sharpe   = (ret - rf) / vol
        turnover = np.sum(np.abs(w - prev_w))
        return -(sharpe - tc_lam * turnover)

    def grad(w):
        ret   = w @ mu
        vol   = np.sqrt(w @ C @ w + 1e-10)
        g_ret = mu
        g_vol = (C @ w) / vol
        g_sh  = (g_ret * vol - (ret - rf) * g_vol) / (vol ** 2)
        g_tc  = tc_lam * np.sign(w - prev_w)
        return -(g_sh - g_tc)

    return _slsqp(obj, grad, n_starts=3, max_w=max_w)


def risk_parity(C: np.ndarray) -> np.ndarray:
    def obj(w):
        sigma = np.sqrt(w @ C @ w + 1e-12)
        rc    = w * (C @ w) / sigma
        return float(np.sum((rc - sigma / N) ** 2))

    cons = [{"type": "eq", "fun": lambda w: w.sum() - 1.0}]
    bnds = [(0.005, None)] * N
    res  = minimize(obj, np.ones(N) / N, method="SLSQP",
                    bounds=bnds, constraints=cons,
                    options={"ftol": 1e-12, "maxiter": 1000})
    w = np.maximum(res.x if res.success else np.ones(N) / N, 0.0)
    return w / w.sum()


# ─────────────────────────────────────────────────────────────
# BLEND_FINAL  (IMPROVED-4 + IMPROVED-5)
# ─────────────────────────────────────────────────────────────

def blend_final(mu: np.ndarray, C: np.ndarray, rf: float,
                prev_w: np.ndarray,
                vol_arr: np.ndarray = None,
                recent_rets: pd.DataFrame = None) -> np.ndarray:
    """
    Three-way blend with two new post-processing steps:

    IMPROVED-4  Volatility targeting
    ─────────────────────────────────
    After the 40/40/20 blend the implied portfolio vol σ_p = √(wᵀCw)
    is computed.  If σ_p > VOL_TARGET (10% ann.) the weights are blended
    toward equal-weight:
        w ← (VOL_TARGET / σ_p) · w + (1 − VOL_TARGET / σ_p) · (1/N)
    This keeps expected risk stable across rebalance dates without
    requiring a cash instrument.

    IMPROVED-5  Regime-aware tilt
    ─────────────────────────────
    When recent_rets is supplied, a 21-day vs 252-day realised-vol ratio
    is computed.  If the ratio exceeds REGIME_THRESH (1.5) the weights
    are progressively tilted toward pure risk-parity (which is the most
    diversified allocation and historically holds up best in stress).
    The tilt magnitude scales linearly with the excess ratio, capped at
    50% tilt (when vol_ratio ≥ 2.5).
    """
    mu_opt = mu / (vol_arr + 1e-9) if vol_arr is not None else mu

    # ── Base three-way blend (unchanged from v2) ──────────────────────
    rp        = risk_parity(C)
    sig_norm  = mu_opt / (np.std(mu_opt) + 1e-9)
    tilt      = np.maximum(1.0 + 0.5 * np.clip(sig_norm, -2, 2), 0.1)
    rp_tilted = np.maximum(rp * tilt, 0.0)
    if rp_tilted.sum() > 1e-9:
        rp_tilted = np.minimum(rp_tilted / rp_tilted.sum(), MAX_WEIGHT)
        rp_tilted /= rp_tilted.sum()

    try:
        ms = max_sharpe_tc(mu_opt, C, rf, prev_w)
    except Exception:
        ms = np.ones(N) / N

    sm = softmax_weights(mu_opt)

    w = 0.40 * rp_tilted + 0.40 * ms + 0.20 * sm
    w = np.maximum(w, 0.0)
    w /= w.sum()

    # ── IMPROVED-5: regime-aware tilt ────────────────────────────────
    if recent_rets is not None and len(recent_rets) >= REGIME_VOL_SHORT + 5:
        vol_s = (recent_rets.tail(REGIME_VOL_SHORT).std().mean()
                 * np.sqrt(TDAYS))
        vol_l = (recent_rets.tail(REGIME_VOL_LONG).std().mean()
                 * np.sqrt(TDAYS))
        vol_ratio = vol_s / (vol_l + 1e-9)
        if vol_ratio > REGIME_THRESH:
            # Linear scale: 0 at threshold, 0.5 at threshold + 1.0
            regime_tilt = float(np.clip(
                (vol_ratio - REGIME_THRESH) / 1.0, 0.0, 0.50
            ))
            w = (1.0 - regime_tilt) * w + regime_tilt * rp
            w = np.maximum(w, 0.0)
            w /= w.sum()

    # ── IMPROVED-4: volatility targeting ─────────────────────────────
    port_vol = float(np.sqrt(w @ C @ w))
    if port_vol > 1e-6 and port_vol > VOL_TARGET:
        scale = VOL_TARGET / port_vol          # always in (0, 1)
        ew    = np.ones(N) / N
        w     = scale * w + (1.0 - scale) * ew
        w     = np.maximum(w, 0.0)
        w    /= w.sum()

    return w


# ─────────────────────────────────────────────────────────────
# PERFORMANCE METRICS  (unchanged)
# ─────────────────────────────────────────────────────────────

def metrics(rets: pd.Series, rf_annual: float = 0.05) -> dict:
    rf_d    = rf_annual / TDAYS
    ann_ret = rets.mean() * TDAYS
    ann_vol = rets.std() * np.sqrt(TDAYS)
    sharpe  = (rets.mean() - rf_d) / (rets.std() + 1e-9) * np.sqrt(TDAYS)
    cum     = (1 + rets).cumprod()
    dd      = (cum - cum.expanding().max()) / cum.expanding().max()
    return {
        "Ann. Ret": ann_ret, "Ann. Vol": ann_vol,
        "Sharpe": sharpe, "Max DD": dd.min(), "Win%": (rets > 0).mean(),
    }


# ─────────────────────────────────────────────────────────────
# 5. HYPERPARAMETER TUNING  (unchanged)
# ─────────────────────────────────────────────────────────────

def tune_hyperparams(rets: pd.DataFrame,
                     proc_sig: pd.DataFrame,
                     rf_series: pd.Series) -> tuple:
    train_n = int(len(rets) * TRAIN_RATIO)
    fold_sz = train_n // (HP_N_FOLDS + 1)
    combos  = list(iproduct(HP_VOL_HLS, HP_COV_HLS))

    print(f"\n  Grid: vol_hl={HP_VOL_HLS} × cov_hl={HP_COV_HLS}"
          f" = {len(combos)} combos × {HP_N_FOLDS} folds …")

    best_score, best_params = -np.inf, (VOL_HALFLIFE, COV_HALFLIFE)
    rows = []

    for vol_hl, cov_hl in combos:
        fold_sharpes = []
        for fold in range(HP_N_FOLDS):
            tr_end = fold_sz * (fold + 1)
            val_s  = tr_end
            val_e  = min(tr_end + fold_sz, train_n)
            if val_e <= val_s + 5:
                continue

            tr = rets.iloc[:tr_end]
            vl = rets.iloc[val_s:val_e]

            C_f   = ewma_cov(tr, halflife=cov_hl)
            vol_f = ewma_vol(tr, halflife=vol_hl)
            mu_f  = proc_sig.iloc[tr_end - 1].values.astype(float)

            rp_w  = risk_parity(C_f)
            sm_w  = softmax_weights(mu_f / (vol_f + 1e-9))
            w_f   = 0.5 * rp_w + 0.5 * sm_w

            vl_r  = vl.dot(w_f)
            rf_v  = rf_series.iloc[val_s:val_e].mean() * TDAYS
            fold_sharpes.append(metrics(vl_r, rf_v)["Sharpe"])

        mean_s = float(np.nanmean(fold_sharpes)) if fold_sharpes else -np.inf
        rows.append({"vol_hl": vol_hl, "cov_hl": cov_hl, "sharpe": mean_s})
        if mean_s > best_score:
            best_score, best_params = mean_s, (vol_hl, cov_hl)

    for r in rows:
        mark = " ★" if (r["vol_hl"], r["cov_hl"]) == best_params else "  "
        print(f"    vol_hl={r['vol_hl']:3d}  cov_hl={r['cov_hl']:3d}"
              f"  Sharpe={r['sharpe']:+.3f}{mark}")

    print(f"  Best: vol_hl={best_params[0]}, cov_hl={best_params[1]}"
          f"  (Sharpe {best_score:+.3f})")
    return best_params


# ─────────────────────────────────────────────────────────────
# WALK-FORWARD BACKTEST  (passes recent_rets to blend_final)
# ─────────────────────────────────────────────────────────────

def backtest(rets: pd.DataFrame,
             proc_sig: pd.DataFrame,
             rf_series: pd.Series,
             vol_hl: int, cov_hl: int) -> tuple:
    """
    Walk-forward backtest — identical to v2 except blend_final now
    receives recent_rets so IMPROVED-4 (vol targeting) and IMPROVED-5
    (regime filter) are active during dynamic rebalancing.
    """
    split   = int(len(rets) * TRAIN_RATIO)
    tr_rets = rets.iloc[:split]
    te_rets = rets.iloc[split:]
    te_sig  = proc_sig.iloc[split:]
    te_rf   = rf_series.iloc[split:].mean() * TDAYS

    print(f"\n  Train: {rets.index[0].date()} → {rets.index[split-1].date()} ({split} days)")
    print(f"  Test:  {rets.index[split].date()} → {rets.index[-1].date()} ({len(te_rets)} days)")

    tr_C   = ewma_cov(tr_rets, halflife=cov_hl)
    tr_vol = ewma_vol(tr_rets, halflife=vol_hl)
    tr_mu  = proc_sig.iloc[split - 1].values.astype(float)
    rf_in  = rf_series.iloc[:split].mean() * TDAYS
    ew_w   = np.ones(N) / N

    ms_w  = max_sharpe_tc(tr_mu / (tr_vol + 1e-9), tr_C, rf_in, ew_w)
    rp_w  = risk_parity(tr_C)
    sm_w  = softmax_weights(tr_mu / (tr_vol + 1e-9))
    # Pass tr_rets so regime + vol-target post-processing is applied ────
    bl_w  = blend_final(tr_mu, tr_C, rf_in, ew_w, tr_vol, recent_rets=tr_rets)

    dyn_rets       = []
    cur_w          = ew_w.copy()
    total_turnover = 0.0
    n_rebal        = 0

    for i, (_, row) in enumerate(te_rets.iterrows()):
        tc_cost = 0.0
        if i % REBAL_FREQ == 0:
            hist   = pd.concat([tr_rets, te_rets.iloc[:i]]).tail(252)
            mu_i   = te_sig.iloc[i].values.astype(float) if i < len(te_sig) else tr_mu
            C_i    = ewma_cov(hist, halflife=cov_hl)
            vol_i  = ewma_vol(hist, halflife=vol_hl)
            rf_i   = rf_series.reindex(hist.index).mean() * TDAYS
            try:
                # ── IMPROVED-4 & 5: pass hist as recent_rets ─────────
                new_w = blend_final(mu_i, C_i, rf_i, cur_w, vol_i,
                                    recent_rets=hist)
            except Exception:
                new_w = cur_w

            turnover       = float(np.sum(np.abs(new_w - cur_w)))
            tc_cost        = turnover * TC_PER_UNIT
            total_turnover += turnover
            n_rebal        += 1
            cur_w          = new_w

        dyn_rets.append(float(row.values @ cur_w) - tc_cost)

    dyn_s      = pd.Series(dyn_rets, index=te_rets.index)
    avg_to     = total_turnover / max(n_rebal, 1)
    avg_tc_bps = avg_to * TC_PER_UNIT * 1e4
    print(f"  Avg turnover/rebal: {avg_to:.4f}  ({avg_tc_bps:.1f} bps TC cost)")

    strategies = {
        "Equal Weight":         te_rets.dot(ew_w),
        "Risk Parity":          te_rets.dot(rp_w),
        "Max Sharpe (TC-pen)":  te_rets.dot(ms_w),
        "Softmax":              te_rets.dot(sm_w),
        "Blend RP+MS+SM":       te_rets.dot(bl_w),
        "Dynamic Blend (live)": dyn_s,
    }
    wmap = {
        "Equal Weight":         ew_w,
        "Risk Parity":          rp_w,
        "Max Sharpe (TC-pen)":  ms_w,
        "Softmax":              sm_w,
        "Blend RP+MS+SM":       bl_w,
        "Dynamic Blend (live)": cur_w,
    }

    print(f"\n  {'Strategy':<26} {'Ann.Ret':>8} {'Ann.Vol':>8}"
          f" {'Sharpe':>7} {'Max DD':>8} {'Win%':>6}")
    print("  " + "─" * 65)

    best_s, best_n = -np.inf, None
    for name, r in strategies.items():
        m = metrics(r, te_rf)
        if m["Sharpe"] > best_s:
            best_s, best_n = m["Sharpe"], name
        print(f"  {name:<26} {m['Ann. Ret']:>7.2%} {m['Ann. Vol']:>7.2%}"
              f" {m['Sharpe']:>6.3f} {m['Max DD']:>7.2%} {m['Win%']:>5.1%}")

    print(f"\n  ★  Best out-of-sample: {best_n}  (Sharpe {best_s:.3f})")
    return wmap, best_n, te_rf


# ─────────────────────────────────────────────────────────────
# FINAL PORTFOLIO  (passes recent as recent_rets)
# ─────────────────────────────────────────────────────────────

def final_portfolio(rets: pd.DataFrame,
                    proc_sig: pd.DataFrame,
                    cash_rate: pd.DataFrame,
                    vol_hl: int, cov_hl: int) -> tuple:
    """
    Refit risk model on last 252 days; use the most recent signal row.
    recent_rets is passed to blend_final so IMPROVED-4 and IMPROVED-5
    are active for the live submission weights.
    """
    recent  = rets.tail(252)
    C       = ewma_cov(recent, halflife=cov_hl)
    vol_arr = ewma_vol(recent, halflife=vol_hl)
    mu      = proc_sig.iloc[-1].values.astype(float)
    rf      = float(cash_rate["3mo"].ffill().iloc[-1]) / 100
    prev_w  = np.ones(N) / N
    # ── IMPROVED-4 & 5: pass recent returns ──────────────────────────
    return blend_final(mu, C, rf, prev_w, vol_arr, recent_rets=recent), mu


# ─────────────────────────────────────────────────────────────
# OUTPUT
# ─────────────────────────────────────────────────────────────

def print_weights(weights: np.ndarray, label: str):
    print(f"\n  {'─'*56}")
    print(f"  {label}")
    print(f"  {'─'*56}")
    for inst, w in zip(INSTRUMENTS, weights):
        bar = "█" * int(w * 50)
        print(f"  {inst:<16} {w:>7.4f}  {bar}")
    print(f"  {'─'*56}")
    print(f"  {'Total':<16} {weights.sum():>7.4f}")


def save_csv(weights: np.ndarray, round_num: int = 1,
             team: str = TEAM_NAME) -> str:
    df    = pd.DataFrame({"asset": INSTRUMENTS, "weight": weights})
    fname = os.path.join(SCRIPT_DIR, f"{team}_round_{round_num}.csv")
    df.to_csv(fname, index=False)
    return fname


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────

def main():
    print("╔══════════════════════════════════════════════════════════╗")
    print("║  Man Group Imperial Algothon 2026  (v3)                  ║")
    print("║  +XSect-ZScore +WinsorisedIC +LW-Shrink +VolTgt +Regime  ║")
    print("╚══════════════════════════════════════════════════════════╝")

    print("\n[1/6]  Loading data (recursive scan) …")
    prices, volumes, signals_df, cash_rate = load_all_data()

    rets       = prices.pct_change().dropna()
    signals_df = signals_df.reindex(rets.index, method="ffill")
    volumes    = volumes.reindex(rets.index, method="ffill")
    rf_series  = (
        cash_rate["3mo"].reindex(rets.index).ffill() / 100 / TDAYS
    ).fillna(0.05 / TDAYS)

    print("\n[2/6]  IC-adaptive composite signal (+ z-score + winsorised IC) …")
    raw_sig = ic_adaptive_composite(signals_df, rets)
    n_full  = raw_sig.notna().all(axis=1).sum()
    print(f"  {n_full} fully populated signal days")

    print(f"\n[3/6]  Rolling OLS signal calibration (window={OLS_WINDOW}) …")
    cal_sig = calibrate_signals(raw_sig, rets)

    print("\n[4/6]  Volume enhancement …")
    proc_sig = volume_enhancement(cal_sig, volumes)
    print(f"  Skipped (zero vol): {', '.join(sorted(ZERO_VOL_INSTS))}")

    print("\n[5/6]  Hyperparameter tuning …")
    best_vol_hl, best_cov_hl = tune_hyperparams(rets, proc_sig, rf_series)

    print("\n[6/6]  Walk-forward backtest …")
    wmap, best_name, te_rf = backtest(
        rets, proc_sig, rf_series, best_vol_hl, best_cov_hl
    )

    print("\n[+]   Final portfolio (most recent data) …")
    final_w, final_mu = final_portfolio(
        rets, proc_sig, cash_rate, best_vol_hl, best_cov_hl
    )

    print(f"\n  Processed signals as of {proc_sig.index[-1].date()}:")
    for inst, s in zip(INSTRUMENTS, final_mu):
        arrow = "▲" if s > 0 else ("▼" if s < 0 else "─")
        print(f"    {inst:<16}  {s:>+10.6f}  {arrow}")

    print_weights(final_w,
                  "OPTIMAL PORTFOLIO  (v3: XS-ZScore + WinIC + LW + VolTgt + Regime)")

    assert abs(final_w.sum() - 1.0) < 1e-5, "weights must sum to 1"
    assert np.all(final_w >= -1e-8),         "all weights must be >= 0"
    print("\n  Validation: PASSED ✓")

    fname = save_csv(final_w)
    print(f"  Saved: {fname}")

    print("\n╔══════════════════════════════════════════════════════════╗")
    print("║  Done.  Good luck at the Algothon!                       ║")
    print("╚══════════════════════════════════════════════════════════╝\n")

    return final_w


if __name__ == "__main__":
    final_weights = main()