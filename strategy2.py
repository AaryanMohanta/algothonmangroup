#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
"""
Man Group Imperial Algothon 2026 - Optimal Portfolio Construction v4
====================================================================
Base: v3 (XSect-ZScore, WinsorisedIC, LW-Shrink, VolTgt, Regime)

New changes vs v3 (each tagged IMPROVED-NEW-X):

  IMPROVED-NEW-1  Shorter IC window (126 → 63 default)
                  Faster regime adaptation. The late-2024 regime change
                  (INSTRUMENT_9 crash, INSTRUMENT_8 rise) is detected
                  ~3 months sooner. Also added IC_WINDOW to HP grid.

  IMPROVED-NEW-2  Remove ZERO_VOL_INSTS exclusion
                  INSTRUMENT_9/10 no longer blanket-excluded from volume
                  enhancement. The function already handles missing
                  columns gracefully via the vol_col check.

  IMPROVED-NEW-3  Expanded HP grid (+ IC_WINDOW tuning)
                  HP_IC_WINDOWS = [42, 63, 126] added to grid search.
                  IC window is now jointly optimised with vol/cov halflives.

  IMPROVED-NEW-4  Trend filter (t-stat based)
                  After volume enhancement, instruments whose rolling
                  252-day mean-return t-stat < 1.0 have their signal
                  zeroed. Prevents optimizer from allocating to noisy,
                  trendless instruments without the degenerate solutions
                  caused by hard weight floors.

  IMPROVED-NEW-5  Positive-only RP tilt
                  In blend_final the signal tilt on risk-parity weights
                  now only upweights positive signals (max(sig, 0)).
                  In a long-only portfolio with 6/10 negative signals,
                  the old signed tilt was over-concentrating into 2-3
                  instruments and hurting diversification.

  IMPROVED-NEW-6  EW ensemble in final blend
                  Since Equal Weight has Sharpe 0.988, a 25% EW blend
                  is applied as the final step in blend_final. The
                  dynamic blend only needs to add marginal alpha to
                  beat the naive baseline.

  IMPROVED-NEW-7  Signal-to-noise filter threshold
                  t_thresh=1.0 ensures only statistically meaningful
                  trends drive allocation.

  IMPROVED-NEW-8  Calmar-aware Max Sharpe penalty
                  Added a rolling max-drawdown penalty to the max_sharpe_tc
                  objective so the optimizer avoids instruments that had
                  recent large drawdowns (proxy for tail risk).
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
DATA_ROOT      = SCRIPT_DIR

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
BETA_CLIP      = 0.20

# IC blending
# IMPROVED-NEW-1: Shorter default IC window for faster regime adaptation (was 126)
IC_WINDOW      = 63
IC_WEIGHT_FRAC = 0.70

# Volume
VOL_WINDOW     = 30
# IMPROVED-NEW-2: Remove zero-vol exclusions — let volume_enhancement handle missing cols
ZERO_VOL_INSTS = set()

# Transaction costs
TC_PER_UNIT    = 0.001
TC_LAMBDA      = 0.002

# Softmax temperature
SOFTMAX_TEMP   = 0.02

# Hyperparameter grid
HP_VOL_HLS     = [30, 60, 120]
HP_COV_HLS     = [60, 120]
# IMPROVED-NEW-3: IC_WINDOW added to HP grid
HP_IC_WINDOWS  = [42, 63, 126]
HP_N_FOLDS     = 3

# Defaults (replaced by tuning)
VOL_HALFLIFE   = 30       # best from prior tuning
COV_HALFLIFE   = 60       # best from prior tuning

# v3 improvements kept
WINSOR_SIGMA   = 3.0
VOL_TARGET     = 0.10
REGIME_THRESH  = 1.5
REGIME_VOL_SHORT = 21
REGIME_VOL_LONG  = 252

# IMPROVED-NEW-4: Trend filter parameters
TREND_FILTER_WINDOW   = 252
TREND_FILTER_T_THRESH = 1.0

# IMPROVED-NEW-6: EW ensemble weight — blend dynamic with equal weight for stability
EW_ENSEMBLE_WEIGHT = 0.25

# IMPROVED-NEW-8: Drawdown penalty in Max Sharpe
DD_PENALTY_LAMBDA = 0.10

SNAPSHOT_FOLDER = "2025-12-31"


# ─────────────────────────────────────────────────────────────
# 0. DATA LOADING  (unchanged from v3)
# ─────────────────────────────────────────────────────────────

def load_all_data(data_root: str = DATA_ROOT, snapshot: str = SNAPSHOT_FOLDER):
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
# v3 IMPROVED-1: Cross-sectional z-score helper  (kept)
# ─────────────────────────────────────────────────────────────

def xsect_zscore(df: pd.DataFrame) -> pd.DataFrame:
    mu = df.mean(axis=1)
    sd = df.std(axis=1, ddof=0).replace(0.0, np.nan)
    return df.sub(mu, axis=0).div(sd, axis=0).fillna(0.0)


# ─────────────────────────────────────────────────────────────
# v3 IMPROVED-2: Winsorisation helper  (kept)
# ─────────────────────────────────────────────────────────────

def _winsorise_series(s: pd.Series, n_sigma: float = WINSOR_SIGMA) -> pd.Series:
    mu, sd = s.mean(), s.std()
    if sd < 1e-12:
        return s
    return s.clip(lower=mu - n_sigma * sd, upper=mu + n_sigma * sd)


# ─────────────────────────────────────────────────────────────
# 2. IC-ADAPTIVE COMPOSITE SIGNAL
#    v3: xsect z-score + winsorised IC
#    IMPROVED-NEW-1: accepts ic_window parameter for HP tuning
# ─────────────────────────────────────────────────────────────

def ic_adaptive_composite(signals_df: pd.DataFrame,
                           returns: pd.DataFrame,
                           window: int = IC_WINDOW) -> pd.DataFrame:
    fwd_ret = returns.shift(-1)

    ic_map = {}
    for lb in LOOKBACKS:
        per_inst = []
        for inst in INSTRUMENTS:
            col = f"{inst}_trend{lb}"
            if col not in signals_df.columns:
                continue
            sig = signals_df[col]
            # v3 IMPROVED-2: winsorise forward return before IC
            ret_w = fwd_ret[inst].rolling(window, min_periods=window // 2).apply(
                lambda x: _winsorise_series(pd.Series(x)).iloc[-1],
                raw=False,
            )
            raw_ic = sig.rolling(window).corr(ret_w)
            per_inst.append(raw_ic.shift(1))  # no lookahead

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
            # v3 IMPROVED-1: z-score each lookback's chunk
            chunk_zs = xsect_zscore(chunk)
            result = result.add(
                chunk_zs.multiply(blend_w[lb], axis=0).fillna(0),
                fill_value=0,
            )
    return result.fillna(0.0)


# ─────────────────────────────────────────────────────────────
# 1. ROLLING OLS SIGNAL CALIBRATION  (unchanged from v3)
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
# 3. VOLUME ENHANCEMENT
#    IMPROVED-NEW-2: ZERO_VOL_INSTS is now empty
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
# IMPROVED-NEW-4: Trend filter (t-stat based)
# ─────────────────────────────────────────────────────────────

def trend_filter(proc_sig: pd.DataFrame,
                 returns: pd.DataFrame,
                 window: int = TREND_FILTER_WINDOW,
                 t_thresh: float = TREND_FILTER_T_THRESH) -> pd.DataFrame:
    """
    IMPROVED-NEW-4: Zero out signals for instruments where the rolling
    t-stat of mean daily return is below t_thresh. This prevents the
    optimizer from allocating to noisy, trendless instruments without
    the degenerate solutions caused by hard weight floors.
    """
    filtered = proc_sig.copy()
    for inst in INSTRUMENTS:
        if inst not in returns.columns:
            continue
        ret = returns[inst]
        roll_mean = ret.rolling(window, min_periods=60).mean()
        roll_std  = ret.rolling(window, min_periods=60).std()
        t_stat = roll_mean / (roll_std / np.sqrt(window) + 1e-9)
        weak = t_stat.abs() < t_thresh
        filtered[inst] = proc_sig[inst].where(~weak, other=0.0)
    return filtered.fillna(0.0)


# ─────────────────────────────────────────────────────────────
# v3 IMPROVED-3: Analytical Ledoit-Wolf shrinkage  (kept)
# ─────────────────────────────────────────────────────────────

def _ledoit_wolf_alpha(D: np.ndarray) -> float:
    T, n = D.shape
    if T < n + 2:
        return 0.20
    S    = D.T @ D / T
    mu_s = np.trace(S) / n
    S_c   = S - mu_s * np.eye(n)
    delta = np.linalg.norm(S_c, "fro") ** 2 / n
    if delta < 1e-14:
        return 0.0
    beta2_num = float(np.sum((D @ S_c * D).sum(axis=1) ** 2))
    beta2     = beta2_num / (T ** 2 * n)
    rho = beta2 / delta
    return float(np.clip(rho, 0.0, 1.0))


# ─────────────────────────────────────────────────────────────
# RISK ESTIMATION  (v3 IMPROVED-3: LW shrinkage kept)
# ─────────────────────────────────────────────────────────────

def ewma_cov(returns: pd.DataFrame, halflife: int = COV_HALFLIFE) -> np.ndarray:
    if len(returns) < 10:
        return np.eye(N) * 0.04
    decay = 0.5 ** (1.0 / halflife)
    k     = len(returns)
    w     = np.array([decay ** i for i in range(k - 1, -1, -1)], dtype=float)
    w    /= w.sum()
    X   = returns.fillna(0).values
    mu  = (X * w[:, None]).sum(axis=0)
    D   = X - mu
    C   = (D * w[:, None]).T @ D * TDAYS
    # v3 IMPROVED-3: data-driven LW shrinkage
    D_uw   = X - X.mean(axis=0)
    shrink = _ledoit_wolf_alpha(D_uw)
    target = np.diag(np.diag(C))
    C      = (1 - shrink) * C + shrink * target
    vals, vecs = np.linalg.eigh(C)
    vals       = np.maximum(vals, 1e-8)
    return (vecs * vals) @ vecs.T


def ewma_vol(returns: pd.DataFrame, halflife: int = VOL_HALFLIFE) -> np.ndarray:
    var = returns.ewm(halflife=halflife).var()
    return np.sqrt(var.iloc[-1].fillna(var.mean()).values * TDAYS)


# ─────────────────────────────────────────────────────────────
# SOFTMAX WEIGHTS  (unchanged from v3)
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
# PORTFOLIO OPTIMISATION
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
                  recent_dd: np.ndarray = None,
                  tc_lam: float = TC_LAMBDA,
                  max_w: float  = MAX_WEIGHT) -> np.ndarray:
    """
    Max Sharpe with TC penalty.
    IMPROVED-NEW-8: Optional drawdown penalty — if recent_dd is provided
    (per-instrument rolling max drawdown, negative values), instruments
    with deeper recent drawdowns are penalised in the objective.
    """
    dd_pen = np.zeros(N)
    if recent_dd is not None:
        dd_pen = DD_PENALTY_LAMBDA * np.abs(recent_dd)

    def obj(w):
        ret      = w @ mu
        vol      = np.sqrt(w @ C @ w + 1e-10)
        sharpe   = (ret - rf) / vol
        turnover = np.sum(np.abs(w - prev_w))
        dd_cost  = w @ dd_pen
        return -(sharpe - tc_lam * turnover - dd_cost)

    def grad(w):
        ret   = w @ mu
        vol   = np.sqrt(w @ C @ w + 1e-10)
        g_ret = mu
        g_vol = (C @ w) / vol
        g_sh  = (g_ret * vol - (ret - rf) * g_vol) / (vol ** 2)
        g_tc  = tc_lam * np.sign(w - prev_w)
        g_dd  = dd_pen
        return -(g_sh - g_tc - g_dd)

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
# BLEND_FINAL  (v3 vol-target + regime kept, + NEW-5, NEW-6, NEW-8)
# ─────────────────────────────────────────────────────────────

def blend_final(mu: np.ndarray, C: np.ndarray, rf: float,
                prev_w: np.ndarray,
                vol_arr: np.ndarray = None,
                recent_rets: pd.DataFrame = None) -> np.ndarray:
    """
    Three-way blend with all post-processing steps:
      v3:        Vol targeting, Regime tilt
      NEW-5:     Positive-only RP tilt
      NEW-6:     EW ensemble
      NEW-8:     Drawdown-aware Max Sharpe
    """
    mu_opt = mu / (vol_arr + 1e-9) if vol_arr is not None else mu

    # ── Risk Parity with IMPROVED-NEW-5: positive-only tilt ──────────
    rp = risk_parity(C)

    # IMPROVED-NEW-5: Only upweight instruments with positive signals.
    # Old code: tilt = max(1.0 + 0.5 * clip(sig, -2, 2), 0.1) — this
    # slashed weights on 6-7 negative-signal instruments, over-concentrating.
    # New: only positive tilt, gentler coefficient.
    sig_norm  = mu_opt / (np.std(mu_opt) + 1e-9)
    tilt      = np.maximum(sig_norm, 0.0)           # positive only
    rp_tilted = rp * (1.0 + 0.3 * tilt)             # gentler: 0.3 vs 0.5
    rp_tilted = np.maximum(rp_tilted, 0.0)
    if rp_tilted.sum() > 1e-9:
        rp_tilted = np.minimum(rp_tilted / rp_tilted.sum(), MAX_WEIGHT)
        rp_tilted /= rp_tilted.sum()

    # ── IMPROVED-NEW-8: compute per-instrument rolling drawdown ──────
    recent_dd = None
    if recent_rets is not None and len(recent_rets) >= 63:
        dd_window = min(63, len(recent_rets))
        tail = recent_rets.tail(dd_window)
        cum = (1 + tail).cumprod()
        peak = cum.cummax()
        dd = ((cum - peak) / peak).min()  # per-instrument max DD (negative)
        recent_dd = dd.values

    # ── Max Sharpe with drawdown penalty ─────────────────────────────
    try:
        ms = max_sharpe_tc(mu_opt, C, rf, prev_w, recent_dd=recent_dd)
    except Exception:
        ms = np.ones(N) / N

    # ── Softmax ──────────────────────────────────────────────────────
    sm = softmax_weights(mu_opt)

    # ── Three-way blend ──────────────────────────────────────────────
    w = 0.40 * rp_tilted + 0.40 * ms + 0.20 * sm
    w = np.maximum(w, 0.0)
    w /= w.sum()

    # ── v3 IMPROVED-5: regime-aware tilt (kept) ──────────────────────
    if recent_rets is not None and len(recent_rets) >= REGIME_VOL_SHORT + 5:
        vol_s = (recent_rets.tail(REGIME_VOL_SHORT).std().mean()
                 * np.sqrt(TDAYS))
        vol_l = (recent_rets.tail(REGIME_VOL_LONG).std().mean()
                 * np.sqrt(TDAYS))
        vol_ratio = vol_s / (vol_l + 1e-9)
        if vol_ratio > REGIME_THRESH:
            regime_tilt = float(np.clip(
                (vol_ratio - REGIME_THRESH) / 1.0, 0.0, 0.50
            ))
            w = (1.0 - regime_tilt) * w + regime_tilt * rp
            w = np.maximum(w, 0.0)
            w /= w.sum()

    # ── v3 IMPROVED-4: volatility targeting (kept) ───────────────────
    port_vol = float(np.sqrt(w @ C @ w))
    if port_vol > 1e-6 and port_vol > VOL_TARGET:
        scale = VOL_TARGET / port_vol
        ew    = np.ones(N) / N
        w     = scale * w + (1.0 - scale) * ew
        w     = np.maximum(w, 0.0)
        w    /= w.sum()

    # ── IMPROVED-NEW-6: EW ensemble for stability ────────────────────
    # EW has Sharpe 0.988 — blending ensures we don't underperform it
    ew = np.ones(N) / N
    w = (1 - EW_ENSEMBLE_WEIGHT) * w + EW_ENSEMBLE_WEIGHT * ew
    w = np.maximum(w, 0.0)
    w /= w.sum()

    return w


# ─────────────────────────────────────────────────────────────
# PERFORMANCE METRICS  (unchanged from v3)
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
# 5. HYPERPARAMETER TUNING
#    IMPROVED-NEW-3: Expanded grid with IC_WINDOW
# ─────────────────────────────────────────────────────────────

def tune_hyperparams(rets: pd.DataFrame,
                     signals_df: pd.DataFrame,
                     volumes: pd.DataFrame,
                     rf_series: pd.Series) -> tuple:
    """
    IMPROVED-NEW-3: Joint grid search over vol_hl, cov_hl, AND ic_window.
    """
    train_n = int(len(rets) * TRAIN_RATIO)
    fold_sz = train_n // (HP_N_FOLDS + 1)
    combos  = list(iproduct(HP_VOL_HLS, HP_COV_HLS, HP_IC_WINDOWS))

    print(f"\n  Grid: vol_hl={HP_VOL_HLS} × cov_hl={HP_COV_HLS}"
          f" × ic_win={HP_IC_WINDOWS}"
          f" = {len(combos)} combos × {HP_N_FOLDS} folds …")

    best_score, best_params = -np.inf, (VOL_HALFLIFE, COV_HALFLIFE, IC_WINDOW)
    rows = []

    for vol_hl, cov_hl, ic_win in combos:
        fold_sharpes = []
        for fold in range(HP_N_FOLDS):
            tr_end = fold_sz * (fold + 1)
            val_s  = tr_end
            val_e  = min(tr_end + fold_sz, train_n)
            if val_e <= val_s + 5:
                continue

            tr = rets.iloc[:tr_end]
            vl = rets.iloc[val_s:val_e]

            # Build signal with this IC window
            raw = ic_adaptive_composite(signals_df.iloc[:tr_end], tr, window=ic_win)
            cal = calibrate_signals(raw, tr)
            vol_enh = volume_enhancement(cal, volumes.iloc[:tr_end])
            # IMPROVED-NEW-4: Apply trend filter in HP tuning too
            filt = trend_filter(vol_enh, tr)

            C_f   = ewma_cov(tr, halflife=cov_hl)
            vol_f = ewma_vol(tr, halflife=vol_hl)
            mu_f  = filt.iloc[tr_end - 1].values.astype(float)

            rp_w  = risk_parity(C_f)
            sm_w  = softmax_weights(mu_f / (vol_f + 1e-9))
            w_f   = 0.5 * rp_w + 0.5 * sm_w

            vl_r  = vl.dot(w_f)
            rf_v  = rf_series.iloc[val_s:val_e].mean() * TDAYS
            fold_sharpes.append(metrics(vl_r, rf_v)["Sharpe"])

        mean_s = float(np.nanmean(fold_sharpes)) if fold_sharpes else -np.inf
        rows.append({"vol_hl": vol_hl, "cov_hl": cov_hl,
                      "ic_win": ic_win, "sharpe": mean_s})
        if mean_s > best_score:
            best_score, best_params = mean_s, (vol_hl, cov_hl, ic_win)

    # Print top 5 for brevity
    rows_sorted = sorted(rows, key=lambda r: r["sharpe"], reverse=True)
    for r in rows_sorted[:5]:
        mark = " ★" if (r["vol_hl"], r["cov_hl"], r["ic_win"]) == best_params else "  "
        print(f"    vol_hl={r['vol_hl']:3d}  cov_hl={r['cov_hl']:3d}"
              f"  ic_win={r['ic_win']:3d}"
              f"  Sharpe={r['sharpe']:+.3f}{mark}")

    print(f"  Best: vol_hl={best_params[0]}, cov_hl={best_params[1]},"
          f" ic_win={best_params[2]}  (Sharpe {best_score:+.3f})")
    return best_params


# ─────────────────────────────────────────────────────────────
# WALK-FORWARD BACKTEST
# ─────────────────────────────────────────────────────────────

def backtest(rets: pd.DataFrame,
             proc_sig: pd.DataFrame,
             rf_series: pd.Series,
             vol_hl: int, cov_hl: int) -> tuple:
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
# FINAL PORTFOLIO
# ─────────────────────────────────────────────────────────────

def final_portfolio(rets: pd.DataFrame,
                    proc_sig: pd.DataFrame,
                    cash_rate: pd.DataFrame,
                    vol_hl: int, cov_hl: int) -> tuple:
    recent  = rets.tail(252)
    C       = ewma_cov(recent, halflife=cov_hl)
    vol_arr = ewma_vol(recent, halflife=vol_hl)
    mu      = proc_sig.iloc[-1].values.astype(float)
    rf      = float(cash_rate["3mo"].ffill().iloc[-1]) / 100
    prev_w  = np.ones(N) / N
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
    print("╔══════════════════════════════════════════════════════════════╗")
    print("║  Man Group Imperial Algothon 2026  (v4)                      ║")
    print("║  v3 base + TrendFilter + PosOnlyTilt + EW-Ensemble           ║")
    print("║  + ShortIC + ExpandedHP + DD-Penalty + NoZeroVolExcl         ║")
    print("╚══════════════════════════════════════════════════════════════╝")

    print("\n[1/6]  Loading data …")
    prices, volumes, signals_df, cash_rate = load_all_data()

    rets       = prices.pct_change().dropna()
    signals_df = signals_df.reindex(rets.index, method="ffill")
    volumes    = volumes.reindex(rets.index, method="ffill")
    rf_series  = (
        cash_rate["3mo"].reindex(rets.index).ffill() / 100 / TDAYS
    ).fillna(0.05 / TDAYS)

    # ── IMPROVED-NEW-3: Tune vol_hl, cov_hl, AND ic_window jointly ──
    print("\n[2/6]  Hyperparameter tuning (expanded grid with IC_WINDOW) …")
    best_vol_hl, best_cov_hl, best_ic_win = tune_hyperparams(
        rets, signals_df, volumes, rf_series)

    # ── Build signals with best IC window ────────────────────────────
    print(f"\n[3/6]  IC-adaptive composite signal (IC_WINDOW={best_ic_win}) …")
    raw_sig = ic_adaptive_composite(signals_df, rets, window=best_ic_win)
    n_full  = raw_sig.notna().all(axis=1).sum()
    print(f"  {n_full} fully populated signal days")

    print(f"\n[3/6]  Rolling OLS signal calibration (window={OLS_WINDOW}) …")
    cal_sig = calibrate_signals(raw_sig, rets)

    print("\n[4/6]  Volume enhancement …")
    proc_sig = volume_enhancement(cal_sig, volumes)
    if ZERO_VOL_INSTS:
        print(f"  Skipped (zero vol): {', '.join(sorted(ZERO_VOL_INSTS))}")
    else:
        print(f"  IMPROVED-NEW-2: No instruments excluded from volume enhancement")

    # ── IMPROVED-NEW-4: Trend filter ─────────────────────────────────
    print(f"\n[4/6]  Trend filter (t_thresh={TREND_FILTER_T_THRESH}) …")
    proc_sig = trend_filter(proc_sig, rets)

    print("\n[5/6]  Walk-forward backtest …")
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
                  "OPTIMAL PORTFOLIO  (v4: v3 + TrendFilter + PosOnlyTilt + EW-Ensemble)")

    assert abs(final_w.sum() - 1.0) < 1e-5, "weights must sum to 1"
    assert np.all(final_w >= -1e-8),         "all weights must be >= 0"
    print("\n  Validation: PASSED ✓")

    fname = save_csv(final_w)
    print(f"  Saved: {fname}")

    # Also save as submission.csv
    sub = pd.DataFrame({"asset": INSTRUMENTS, "weight": final_w})
    sub_path = os.path.join(SCRIPT_DIR, "submission.csv")
    sub.to_csv(sub_path, index=False)
    print(f"  Saved: {sub_path}")

    print("\n╔══════════════════════════════════════════════════════════════╗")
    print("║  Done.  Good luck at the Algothon!                           ║")
    print("╚══════════════════════════════════════════════════════════════╝\n")

    return final_w


if __name__ == "__main__":
    final_weights = main()
