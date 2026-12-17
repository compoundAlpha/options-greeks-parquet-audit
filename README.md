# options-greeks-parquet-audit

A fast, low-RAM Python **Derivatives Data Pipeline**, **Vectorized Black-76 Option Greeks & GEX Calculator**, and **Bid-Ask Spread Liquidity Auditor** built with PyArrow, NumPy, SciPy, and Matplotlib.

> **Synthetic Demo Notice (`SYNTHETIC_DEMO`):** This repository ships with a deterministic synthetic options-on-futures (`SYNTH_FUT`) and index option-chain (`SYNTH_IDX`) generator. It contains zero private strategies, zero broker API keys, and zero personal paths.

---

## Architecture Overview

```text
+-----------------------------------+
| src/parquet_vault.py              |
| - Deterministic SYNTHETIC_DEMO    |
|   multi-expiry chain generator    |
| - Strict PyArrow schema & UTC     |
| - ZSTD cache-first Parquet vault  |
+-----------------+-----------------+
                  |
                  v
+-----------------------------------+     +-----------------------------------+
| src/black76_greeks.py             |     | src/liquidity_audit.py            |
| - Vectorized Black-76 pricer      |     | - ATM +/- 5 strike windowing      |
| - Hybrid Newton-Raphson + Brent   |     | - Active bar density (%)          |
|   implied volatility solver       |     | - Median spread (bps & % prem)    |
| - Delta, Gamma, Vega, Theta       |     | - Illiquid-bar skip rate (%)      |
| - Net GEX & 25-Delta IV Skew      |     | - T-2 devolvement & gamma pin     |
+-----------------+-----------------+     +-----------------+-----------------+
                  |                                         |
                  +-------------------+---------------------+
                                      |
                                      v
                    +-----------------------------------+
                    | src/generate_report.py            |
                    | - reports/liquidity_greeks_audit.md
                    | - reports/figures/*.png (300 DPI) |
                    +-----------------------------------+
```

---

## Quantitative Methodology

### 1. Black-76 Option Pricing & Hybrid IV Solver (`src/black76_greeks.py`)
For forward/futures price $F$, strike $K$, time to expiry $T$ (ACT/365), continuously compounded rate $r$, discount factor $D = e^{-rT}$, and volatility $\sigma$:

$$
d_1 = \frac{\ln(F/K) + \frac{1}{2}\sigma^2 T}{\sigma\sqrt{T}}, \qquad d_2 = d_1 - \sigma\sqrt{T}
$$

- **Prices:** $C = D\big[F\Phi(d_1) - K\Phi(d_2)\big]$ and $P = D\big[K\Phi(-d_2) - F\Phi(-d_1)\big]$.
- **Hybrid Implied Volatility Solver:** Enforces discounted no-arbitrage bounds first, runs vectorized damped Newton-Raphson seeded by a Brenner-Subrahmanyam approximation, and automatically falls back to `scipy.optimize.brentq` on low-vega deep wings.
- **25-Delta Skew & Butterfly:** Interpolates $\text{IV}_{25\Delta\text{ Put}}$ at $\Delta_P = -0.25$ and $\text{IV}_{25\Delta\text{ Call}}$ at $\Delta_C = +0.25$ to measure risk reversal ($\text{IV}_{25\Delta P} - \text{IV}_{25\Delta C}$) and wing curvature.
- **Net Gamma Exposure (GEX) Proxy:** Estimates dealer gamma exposure per $1\%$ forward move assuming dealers are net long Calls ($+$) and net short Puts ($-$):

$$
\text{GEX}_{\text{strike}} = \sum (\pm 1)\,\Gamma \cdot \text{OI} \cdot \text{Multiplier} \cdot F^2 \cdot 0.01
$$

### 2. Compressed Parquet Vault (`src/parquet_vault.py`)
- Stores UTC-aware timestamps (`timestamp[us, tz=UTC]`) in ZSTD-compressed Apache Parquet under `data/raw/`.
- Validates Arrow types, non-null constraints, `SYNTHETIC_DEMO` origin metadata, and quote invariants (`0 <= bid <= ask`, positive strikes/forwards).
- Supports cache-first loading with PyArrow column projection and predicate pushdown.

### 3. Bid-Ask Liquidity Auditor & T-2 Risk Gate (`src/liquidity_audit.py`)
- Filters each snapshot to **ATM ± 5 strikes** relative to the live forward price.
- Tracks **active bar density %** (`volume > 0` and valid two-sided quotes), **median bid-ask spread** in bps of underlying and % of option mid premium, and **illiquid-bar skip rates**.
- Flags expiries at or below **2.0 DTE** (`T-2_DEVOLVEMENT_BLOCK` for futures options subject to delivery/devolvement risk; `T-2_GAMMA_PIN_RISK` for cash-settled index options near ATM).

---

## Quickstart

### 1. Setup Virtual Environment & Install Dependencies
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Run the End-to-End Audit Pipeline
```bash
python -m src.generate_report
```
This builds (or loads from cache) `data/raw/synthetic_options_chain.parquet`, computes vectorized IVs, Greeks, GEX, and ATM ± 5 liquidity diagnostics, writes [`reports/liquidity_greeks_audit.md`](reports/liquidity_greeks_audit.md), and exports the 3 charts below.

### 3. Run the Test Suite
```bash
pytest -q
```

---

## Generated Audit Charts

| Chart | Description |
| --- | --- |
| ![IV Smile and 25-Delta Skew](reports/figures/iv_smile_and_skew.png) | **Implied Volatility Smile & 25-Delta Skew** — Compares `NEAR` vs. `NEXT` expiry OTM-anchored smiles and ±25Δ risk reversals for `SYNTH_IDX`. |
| ![GEX and OI Profile](reports/figures/gex_and_oi_profile.png) | **Call/Put OI Walls & Net GEX Profile** — Visualizes strike-level open interest concentrations, Zero-Gamma crossing, and Net GEX regime. |
| ![Bid-Ask Spread Heatmap](reports/figures/spread_liquidity_heatmap.png) | **Bid-Ask Spread % of Premium Heatmap** — Maps median quote width across ATM ± 5 moneyness tiers and UTC trading session hours. |

---

## Repository Structure

```text
options-greeks-parquet-audit/
├── .github/workflows/ci.yml        # GitHub Actions pytest CI workflow
├── .gitignore                      # Ignores .venv/, __pycache__/, data/raw/, .env
├── pyproject.toml                  # Pytest pythonpath & testpaths config
├── requirements.txt                # Runtime & test dependencies
├── README.md
├── reports/
│   ├── liquidity_greeks_audit.md   # Generated audit summary report
│   └── figures/
│       ├── iv_smile_and_skew.png
│       ├── gex_and_oi_profile.png
│       └── spread_liquidity_heatmap.png
├── src/
│   ├── __init__.py
│   ├── parquet_vault.py            # Synthetic chain generator & ZSTD Parquet vault
│   ├── black76_greeks.py           # Vectorized Black-76, IV solver, GEX & skew
│   ├── liquidity_audit.py          # ATM +/- 5 spread auditor & T-2 expiry gates
│   └── generate_report.py          # End-to-end report & 300-DPI chart builder
└── tests/
    └── test_greeks_and_vault.py    # 14 unit & integration tests
```

---

## Limitations & Disclaimer

- **Limitations:** Synthetic quote generation uses smooth parametric volatility smiles and stylized U-shaped liquidity rather than microstructure tick order books. GEX assumes a standard dealer long-call / short-put inventory sign convention that varies in real markets.
- **Educational Disclaimer:** All code, data (`SYNTHETIC_DEMO`), and reports in this repository are strictly for educational, research, and software engineering demonstration purposes only and do not constitute investment or trading advice.
