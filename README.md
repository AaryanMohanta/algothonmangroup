# Man Group × Imperial Algothon 2026

Our submission for the Man Group / Imperial College London Quant Hackathon 2026. The goal: build the best multi-asset portfolio you can across 10 instruments, with real transaction costs, regime changes, and a live scoring system keeping you honest.

---

## What We Built

At its core, this is a momentum strategy — but one that's had a lot of thought put into *why* naive momentum breaks down, and how to fix each failure mode systematically.

The universe is 10 assets spanning equities, bonds, gold, oil, and crypto:

| | Asset | Volatility | Our Cap |
|-|-------|-----------|---------|
| I1 | SPY — S&P 500 | ~15% | 40% |
| I2 | QQQ — Nasdaq | ~19% | 40% |
| I3 | EFA — International Equities | ~15% | 35% |
| I4 | EEM — Emerging Markets | ~17% | 35% |
| I5 | TLT — Long-Duration Bonds | ~13% | 40% |
| I6 | IEF — Mid-Duration Bonds | ~6% | 40% |
| I7 | GLD — Gold | ~12% | 30% |
| I8 | WTI — Oil | ~32% | 20% |
| I9 | BTC — Bitcoin | ~56% | 10% |
| I10 | ETH — Ethereum | ~72% | 10% |

The weight caps aren't arbitrary. BTC and ETH have such enormous volatility that even a 10% allocation contributes disproportionate risk — leaving them uncapped would have the portfolio effectively become a crypto bet.

---

## How the Signal Pipeline Works

We start from raw trend signals at four lookback horizons (4, 8, 16, 32 days) and process them through several stages before anything touches the optimiser.

```
Raw trend signals (4/8/16/32 day lookbacks)
          │
          ▼
  Cross-sectional z-score          ← levels the playing field between lookbacks
          │
          ▼
  IC-adaptive blend                ← weight each lookback by how predictive it's been
          │
          ▼
  Rolling OLS calibration          ← translate signal strength into expected return units
          │
          ▼
  Volume enhancement               ← scale up signals on high-volume days
          │
          ▼
  Hyperparameter tuning            ← find the best vol/cov halflives via walk-forward CV
          │
          ▼
  Portfolio optimisation           ← blend of RP, Max-Sharpe, Softmax, Equal-Weight
          │
          ▼
  Regime + vol-target overlay      ← de-risk in stress, cap portfolio vol at 10%
          │
          ▼
  Final weights  →  team_round_1.csv
```

---

## The Decisions That Actually Mattered

**Using |IC| instead of clipping IC to zero**

The original approach clipped negative ICs to zero when weighting lookbacks. This sounds reasonable — why favour a lookback that's been negatively predictive? — but it caused a real problem. Equity instruments (I1–I4) exhibit short-term mean reversion, so their ICs are *consistently negative* across all lookbacks. Clipping everything to zero meant all lookbacks got equal weight for equities, throwing away the discrimination that IC is supposed to provide. Switching to absolute IC and letting the downstream OLS calibration handle sign inversion fixed this.

**Cross-sectional z-scoring before IC blending**

Short-lookback signals (4 days) have much larger variance than long-lookback signals (32 days) just because of how they're constructed. Without normalising, the IC-weighted blend was inadvertently biased toward short lookbacks regardless of their actual predictive quality. Z-scoring each lookback's signals cross-sectionally before blending puts them all on a level playing field.

**Analytical Ledoit-Wolf shrinkage instead of a fixed constant**

With N=10 assets and ~252 days of history, the optimal shrinkage intensity toward the diagonal is around 20–40%. The previous version used a fixed 5%, which left the covariance matrix poorly conditioned and caused Max-Sharpe to over-concentrate in directions that look great in-sample but are mostly noise. The OAS closed-form estimator picks the right intensity automatically.

**Adding an equal-weight floor to the portfolio blend**

We ran the backtest with and without an equal-weight component. Out-of-sample, the pure signal-driven blend hit a Sharpe of ~0.97. Equal-weight alone hit ~0.99. So we added a 20% EW floor to the blend — not because we think signals are useless, but because a diversification anchor reduces the damage from noisy signal estimates on any given rebalance day.

```
Final weights = 0.35 × RP-Tilt  +  0.30 × Max-Sharpe  +  0.15 × Softmax  +  0.20 × Equal-Weight
```

**Regime awareness**

Two regime signals act as overlays on top of the base blend:

- *Volatility regime*: when short-term realised vol (21d) is more than 1.5× long-term (252d), we progressively tilt toward risk-parity. The tilt scales linearly with how far above the threshold we are.
- *Bond momentum*: when TLT/IEF have rallied >2% cumulatively over 21 days, that's a classic flight-to-safety signal. We tilt toward risk-parity here too — independently of the vol ratio, since the two signals capture different things.

**Per-instrument IC windows**

Equities tend to exhibit momentum on longer horizons. Crypto, oil, and bonds respond to faster cycles. Using a 63-day IC window for those and 126-day for equities lets each asset's signal be judged against the horizon that actually matters for it.

---

## Running It

```bash
pip install numpy pandas scipy
python strategy2.py
```

This will:
1. Load data from `data/2025-09-30/`
2. Run the signal pipeline
3. Grid-search hyperparameters via walk-forward cross-validation
4. Print a full backtest comparison table
5. Output `team_round_1.csv` with the final weights

To use an earlier data snapshot, change `SNAPSHOT_FOLDER` near the top of `strategy2.py`.

---

## Repo Layout

```
man-imperial-algothon-2026/
├── strategy2.py           # everything — signal pipeline, optimiser, backtest
├── data/
│   ├── 2024-12-31/
│   ├── 2025-02-28/
│   ├── 2025-05-30/
│   └── 2025-09-30/        ← active snapshot
├── presentation/
│   └── hackathon_challenge.pptx
├── team_round_1.csv        ← submitted weights
└── README.md
```

---

## Key Parameters

| Parameter | Value | What it does |
|-----------|-------|-------------|
| `LOOKBACKS` | [4, 8, 16, 32] | Trend signal horizons in days |
| `REBAL_FREQ` | 21 | How often we rebalance (roughly monthly) |
| `OLS_WINDOW` | 252 | History used to calibrate signal → return mapping |
| `IC_WINDOW` | 126 / 63 | IC estimation window (equities / everything else) |
| `VOL_TARGET` | 10% | Portfolio vol cap — de-risks by blending toward EW |
| `REGIME_THRESH` | 1.5 | Short/long vol ratio that triggers regime tilt |
| `TC_PER_UNIT` | 0.1% | Transaction cost applied per unit of turnover |
| `TRAIN_RATIO` | 0.75 | Fraction of history used for training |
