# Algothon 2026 — Man Group

## Challenge
Allocate weights across 10 instruments to maximise out-of-sample Sharpe.
Constraints: weights sum to 1.0, all >= 0.0 (long-only).

## Data Insights

| Cluster | Instruments | Ann. Vol | Notes |
|---------|-------------|----------|-------|
| Equities | 1–4 | 15–19% | Highly correlated (0.72–0.93) |
| Bonds | 5–6 | 6–13% | Negatively correlated with equities |
| Diversifier | 7 | 12% | Low correlation, good risk-reward |
| Alt / Commodity | 8 | 32% | Moderate equity correlation |
| Crypto | 9–10 | 57–72% | Very high vol, mutually correlated |

## Architecture

### Layer 1: Features
- Combined trend signals (4/8/16/32 day, AHL-style weighting: 35/30/20/15%)
- 60-day rolling covariance with 30% shrinkage to diagonal
- EWMA volatility for regime detection

### Layer 2: 10 Strategies
MinVariance, MinVarMomentum (0.3), MinVarMomentumAggressive (0.5),
InverseVol, InvVolMomentum, PureMomentum, MVO (γ=2), MVO Conservative (γ=5),
MaxDiversification, Equal Weight

### Layer 3: SHOR-PSRO Meta-Strategy
σ_hybrid = (1−λ)·σ_ORM + λ·σ_Softmax, λ anneals 0.3 → 0.05

## Backtest Results (OOS: last 20% of data)
- **Sharpe: 2.68** | Annual return: 5.7% | Annual vol: 8.5% | Max DD: -6.3%
- Estimated forward vol: ~4.3% annualised

## Round 1 Allocation (meta selected MinVar family)
- INSTRUMENT_6: 64.8% (lowest vol asset — dominates min-var)
- INSTRUMENT_7: 13.4% (diversifier)
- INSTRUMENT_3: 6.8% | INSTRUMENT_8: 5.7% | INSTRUMENT_4: 4.7%
- INSTRUMENT_1: 3.2% | INSTRUMENT_9: 1.5%

## Usage
```bash
python bot.py --backtest --prices prices.csv --signals signals.csv --volumes volumes.csv --cashrate cash_rate.csv
python bot.py --round 1 --team my_team --outdir .
```
