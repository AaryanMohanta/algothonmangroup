#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

"""
Backtest Runner for:
    Man Group Imperial Algothon 2026
    Strategy: IC Blend + OLS Calib + Volume + TC + HP Tune + Softmax  (v2)
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import bstrategy as strategy


# ─────────────────────────────────────────────────────────────
# HELPER: BUILD PROCESSED SIGNAL  (mirrors strategy.main())
# ─────────────────────────────────────────────────────────────

def build_processed_signal(prices, volumes, signals_df):
    """Replicate the three signal-processing steps from strategy.main()."""
    rets       = prices.pct_change().dropna()
    signals_df = signals_df.reindex(rets.index, method="ffill")
    volumes    = volumes.reindex(rets.index, method="ffill")

    raw_sig  = strategy.ic_adaptive_composite(signals_df, rets)
    cal_sig  = strategy.calibrate_signals(raw_sig, rets)
    proc_sig = strategy.volume_enhancement(cal_sig, volumes)

    return rets, proc_sig


# ─────────────────────────────────────────────────────────────
# MAIN BACKTEST
# ─────────────────────────────────────────────────────────────

def run_single_backtest():
    """
    Load data, run signal pipeline, tune hyperparameters, then backtest.
    Returns equity curves, metrics, and the name of the best strategy.
    """
    print("\n[1/4]  Loading data …")
    prices, volumes, signals_df, cash_rate = strategy.load_all_data()

    print("\n[2/4]  Building processed signal …")
    rets, proc_sig = build_processed_signal(prices, volumes, signals_df)

    rf_series = (
        cash_rate["3mo"].reindex(rets.index).ffill() / 100 / strategy.TDAYS
    ).fillna(0.05 / strategy.TDAYS)

    print("\n[3/4]  Hyperparameter tuning …")
    best_vol_hl, best_cov_hl = strategy.tune_hyperparams(rets, proc_sig, rf_series)

    print("\n[4/4]  Walk-forward backtest …")
    wmap, best_name, test_rf = strategy.backtest(
        rets, proc_sig, rf_series, best_vol_hl, best_cov_hl
    )

    # ── Reconstruct equity curves ────────────────────────────
    split     = int(len(rets) * strategy.TRAIN_RATIO)
    test_rets = rets.iloc[split:]

    equity_curves = {}
    for name, w in wmap.items():
        if name == "Dynamic Blend (live)":
            # Dynamic strategy: rebuild day-by-day with TC deduction
            train_rets = rets.iloc[:split]
            test_sig   = proc_sig.iloc[split:]
            cur_w      = np.ones(strategy.N) / strategy.N
            dyn_rets   = []

            for i, (_, row) in enumerate(test_rets.iterrows()):
                tc_cost = 0.0
                if i % strategy.REBAL_FREQ == 0:
                    hist   = pd.concat([train_rets, test_rets.iloc[:i]]).tail(252)
                    mu_i   = (test_sig.iloc[i].values.astype(float)
                               if i < len(test_sig)
                               else proc_sig.iloc[-1].values.astype(float))
                    C_i    = strategy.ewma_cov(hist, halflife=best_cov_hl)
                    vol_i  = strategy.ewma_vol(hist, halflife=best_vol_hl)
                    rf_i   = rf_series.reindex(hist.index).mean() * strategy.TDAYS
                    try:
                        new_w    = strategy.blend_final(mu_i, C_i, rf_i, cur_w, vol_i,
                                                        recent_rets=hist)
                        tc_cost  = float(np.sum(np.abs(new_w - cur_w))) * strategy.TC_PER_UNIT
                        cur_w    = new_w
                    except Exception:
                        pass
                dyn_rets.append(float(row.values @ cur_w) - tc_cost)

            r_series = pd.Series(dyn_rets, index=test_rets.index)
        else:
            r_series = test_rets.dot(w)

        equity_curves[name] = (1 + r_series).cumprod()

    # ── Per-strategy metrics ─────────────────────────────────
    perf = {}
    for name, eq in equity_curves.items():
        r = eq.pct_change().dropna()
        perf[name] = strategy.metrics(r, rf_annual=test_rf)

    return equity_curves, perf, best_name


# ─────────────────────────────────────────────────────────────
# DISPLAY
# ─────────────────────────────────────────────────────────────

def print_metrics_table(perf: dict, best_name: str = None):
    print(f"\n{'Strategy':<26} {'Ann. Ret':>9} {'Ann. Vol':>9}"
          f" {'Sharpe':>8} {'Max DD':>9} {'Win%':>7}")
    print("─" * 74)
    for name, m in perf.items():
        flag = " ◄ best" if name == best_name else ""
        print(f"{name:<26} {m['Ann. Ret']:>8.2%} {m['Ann. Vol']:>8.2%}"
              f" {m['Sharpe']:>7.3f} {m['Max DD']:>8.2%} {m['Win%']:>6.1%}{flag}")


def plot_equity_curves(equity_curves: dict):
    plt.figure(figsize=(11, 6))
    styles = ["-", "--", "-.", ":", "-", "--"]
    for (name, eq), ls in zip(equity_curves.items(), styles):
        lw = 2.2 if "Dynamic" in name or "Blend" in name else 1.4
        plt.plot(eq.index, eq.values, linestyle=ls, linewidth=lw, label=name)
    plt.legend(fontsize=9)
    plt.grid(True, alpha=0.25)
    plt.xlabel("Date")
    plt.ylabel("Cumulative growth (× initial capital)")
    plt.title("Algothon 2026 — Strategy equity curves (test period)")
    plt.tight_layout()
    plt.show()


# ─────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────

def main():
    print("╔══════════════════════════════════════════════════════════╗")
    print("║   Man Group Imperial Algothon 2026 — Backtest Runner     ║")
    print("╚══════════════════════════════════════════════════════════╝")

    equity_curves, perf, best_name = run_single_backtest()

    print("\n── Backtest Performance Summary (Test Period) ──")
    print_metrics_table(perf, best_name)

    plot_equity_curves(equity_curves)


if __name__ == "__main__":
    main()