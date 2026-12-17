# Options Greeks, GEX & Bid-Ask Liquidity Audit Report

> **Dataset Classification:** `SYNTHETIC_DEMO` (deterministic synthetic options-on-futures & index option chain).  
> **Educational & Portfolio Notice:** All quotes, volumes, open interest, and exposures are synthetically generated for quantitative engineering demonstration. This report does not constitute financial advice or live trading signals.

---

## 1. Pipeline & Storage Telemetry

| Metric | Value |
| --- | --- |
| Parquet Cache Artifact | `data/raw/synthetic_options_chain.parquet` |
| Cache Hit on Run | `False` |
| Total Quote Rows | `21,528` |
| Compressed Parquet Size (ZSTD) | `455.8 KB` |
| In-Memory DataFrame Footprint | `8.00 MB` |
| Parquet Load / Generate Latency | `0.190 s` |
| Vectorized IV + Greeks Latency | `5.988 s` |
| IV Solver Convergence Rate | `100.00%` |
| IV Recovery RMSE (All Converged / Liquid Bars) | `0.03538` / `0.00468` |
| Latest Snapshot Timestamp (UTC) | `2026-06-15T19:55:00+00:00` |

---

## 2. Implied Volatility Smile & 25-Delta Skew

25-delta skew is computed as $\text{IV}_{25\Delta\text{ Put}} - \text{IV}_{25\Delta\text{ Call}}$ in volatility points (vp), and 25-delta butterfly as $\frac{1}{2}(\text{IV}_{25\Delta\text{ Put}} + \text{IV}_{25\Delta\text{ Call}}) - \text{IV}_{\text{ATM}}$.

| Symbol | Expiry | DTE | ATM IV | 25D Put IV | 25D Call IV | 25D Skew (vp) | 25D BF (vp) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| SYNTH_IDX | NEAR | 1.73 | 13.57% | 14.32% | 13.04% | +1.28 | +0.11 |
| SYNTH_IDX | NEXT | 15.73 | 16.48% | 19.62% | 14.81% | +4.81 | +0.73 |
| SYNTH_IDX | FAR | 36.73 | 17.65% | 23.58% | 15.16% | +8.42 | +1.71 |
| SYNTH_FUT | NEAR | 1.73 | 25.55% | 26.05% | 25.19% | +0.86 | +0.07 |
| SYNTH_FUT | NEXT | 15.73 | 23.48% | 25.13% | 22.77% | +2.36 | +0.47 |
| SYNTH_FUT | FAR | 36.73 | 22.64% | 25.51% | 21.91% | +3.60 | +1.07 |

![Implied Volatility Smile and 25-Delta Skew](figures/iv_smile_and_skew.png)

---

## 3. Dealer Net Gamma Exposure (GEX) & OI Walls

> **Modeling Proxy:** Assumes dealers are net long Calls ($+\Gamma$) and net short Puts ($-\Gamma$), scaled per 1% underlying forward move: $\text{GEX} = \pm \Gamma \cdot \text{OI} \cdot \text{Multiplier} \cdot F^2 \cdot 0.01$.

| Symbol | Forward | Call Wall Strike (OI) | Put Wall Strike (OI) | Aggregate Net GEX / 1% Move | Zero-Gamma Level | Regime |
| --- | --- | --- | --- | --- | --- | --- |
| `SYNTH_IDX` | `22,487.80` | `22,900` (`67,745`) | `22,100` (`62,543`) | `+993.00M` | `22,508.4` | `POSITIVE_GAMMA` |
| `SYNTH_FUT` | `2,408.29` | `2,475` (`46,295`) | `2,350` (`43,982`) | `+113.60M` | `2,411.8` | `POSITIVE_GAMMA` |

![GEX and Open Interest Profile](figures/gex_and_oi_profile.png)

---

## 4. ATM +/- 5 Bid-Ask Liquidity Audit & T-2 Expiry Risk Gates

Liquidity gate thresholds applied across the **ATM ± 5 strikes** execution window:
- **Max Spread (% of Mid Premium):** `5.0%`
- **Max Spread (bps of Forward):** `50.0 bps`
- **Minimum Bid / Volume:** `0.05` / `1`
- **T-2 Expiry Gate:** `dte <= 2.0` triggers `T-2_DEVOLVEMENT_BLOCK` for futures options and `T-2_GAMMA_PIN_RISK` for index options.

| Symbol | Instrument | Expiry | ATM+/-5 Bars | Active Density | Med Spread (bps) | Med Spread (% Prem) | P90 Spread (% Prem) | Illiquid Skip | Min DTE | T-2 Flag | Expiry Gate Status | Gamma Pin Bars |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SYNTH_FUT | FUTURES_OPTION | NEAR | 1716 | 86.0% | 0.83 | 3.92% | 31.58% | 43.9% | 1.73 | True | T-2_DEVOLVEMENT_BLOCK | 32.6% |
| SYNTH_FUT | FUTURES_OPTION | NEXT | 1716 | 88.9% | 3.75 | 3.16% | 8.71% | 31.8% | 15.73 | False | NORMAL | 0.0% |
| SYNTH_FUT | FUTURES_OPTION | FAR | 1716 | 85.6% | 8.68 | 4.02% | 12.41% | 41.7% | 36.73 | False | NORMAL | 0.0% |
| SYNTH_IDX | INDEX_OPTION | NEAR | 1716 | 98.0% | 0.43 | 1.87% | 3.73% | 6.0% | 1.73 | True | T-2_GAMMA_PIN_RISK | 82.3% |
| SYNTH_IDX | INDEX_OPTION | NEXT | 1716 | 98.7% | 1.76 | 1.59% | 2.74% | 1.3% | 15.73 | False | NORMAL | 0.0% |
| SYNTH_IDX | INDEX_OPTION | FAR | 1716 | 98.0% | 3.97 | 1.98% | 3.48% | 3.4% | 36.73 | False | NORMAL | 0.0% |

![Bid-Ask Spread Liquidity Heatmap](figures/spread_liquidity_heatmap.png)

---

## 5. Limitations & Assumptions

1. **Synthetic Data Only:** All bars are generated deterministically via `src/parquet_vault.py` (`SYNTHETIC_DEMO`). Real exchange order books exhibit discontinuous limit-order queue dynamics, auction imbalances, and tick-size constraints not captured here.
2. **Dealer GEX Positioning Proxy:** Standard public GEX conventions assume dealers are long calls and short puts. Actual market-maker inventory depends on customer flow direction and cross-expiry hedging.
3. **Black-76 Framework:** Assumes frictionless European exercise on forwards/futures with deterministic risk-free rate and flat intra-bar volatility.
