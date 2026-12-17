"""End-to-end pipeline runner, chart generator, and markdown audit report builder."""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.black76_greeks import (
    black76_greeks,
    compute_25d_skew,
    compute_gex_profile,
    implied_volatility_black76,
)
from src.liquidity_audit import (
    LiquidityGateConfig,
    build_spread_heatmap_matrix,
    run_liquidity_audit,
)
from src.parquet_vault import ParquetVault, SYNTHETIC_LABEL


def _apply_clean_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "#ffffff",
            "axes.facecolor": "#fbfcfd",
            "axes.edgecolor": "#cbd5e1",
            "axes.linewidth": 0.9,
            "grid.color": "#e2e8f0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.frameon": True,
            "legend.facecolor": "#ffffff",
            "legend.edgecolor": "#cbd5e1",
        }
    )


def _extract_otm_smile(expiry_df: pd.DataFrame) -> pd.DataFrame:
    """Select active two-sided OTM puts (K < F) and calls (K >= F) for a clean smile."""
    fwd = float(expiry_df["forward_price"].median())
    otm_mask = ((expiry_df["option_type"] == "P") & (expiry_df["strike"] < fwd)) | (
        (expiry_df["option_type"] == "C") & (expiry_df["strike"] >= fwd)
    )
    active_mask = (expiry_df["bid"] >= 0.05) & np.isfinite(expiry_df["iv"])
    smile = expiry_df.loc[otm_mask & active_mask].sort_values("strike").copy()
    smile["moneyness_pct"] = (smile["strike"] / fwd - 1.0) * 100.0
    return smile


def _plot_iv_smile_and_skew(
    snapshot_df: pd.DataFrame,
    skew_metrics: dict[str, dict[str, float]],
    output_path: Path,
) -> None:
    _apply_clean_style()
    fig, ax = plt.subplots(figsize=(10.5, 6.0), dpi=300)

    palette = {"NEAR": "#c85a32", "NEXT": "#1f5a8a"}
    labels = {"NEAR": "NEAR Expiry (~1.7 DTE)", "NEXT": "NEXT Expiry (~15.7 DTE)"}

    for bucket in ("NEAR", "NEXT"):
        sub = snapshot_df.loc[snapshot_df["expiry_bucket"] == bucket]
        smile = _extract_otm_smile(sub)
        ax.plot(
            smile["moneyness_pct"],
            smile["iv"] * 100.0,
            marker="o",
            markersize=5.2,
            linewidth=2.2,
            color=palette[bucket],
            label=labels[bucket],
        )

        # Highlight interpolated 25-delta call and put points
        sk = skew_metrics[bucket]
        puts = sub.loc[sub["option_type"] == "P"].sort_values("delta")
        calls = sub.loc[sub["option_type"] == "C"].sort_values("delta")
        if math.isfinite(sk["iv_25d_put"]) and len(puts) >= 2:
            mny_25p = float(
                np.interp(
                    -0.25,
                    puts["delta"].to_numpy(),
                    ((puts["strike"] / puts["forward_price"] - 1.0) * 100.0).to_numpy(),
                )
            )
            ax.scatter(
                [mny_25p],
                [sk["iv_25d_put"] * 100.0],
                s=95,
                marker="D",
                facecolor="#ffffff",
                edgecolor=palette[bucket],
                linewidth=2.0,
                zorder=5,
            )
        if math.isfinite(sk["iv_25d_call"]) and len(calls) >= 2:
            mny_25c = float(
                np.interp(
                    0.25,
                    calls["delta"].to_numpy(),
                    ((calls["strike"] / calls["forward_price"] - 1.0) * 100.0).to_numpy(),
                )
            )
            ax.scatter(
                [mny_25c],
                [sk["iv_25d_call"] * 100.0],
                s=95,
                marker="D",
                facecolor="#ffffff",
                edgecolor=palette[bucket],
                linewidth=2.0,
                zorder=5,
            )

    ax.axvline(0.0, color="#475569", linestyle="--", linewidth=1.2, label="ATM Forward (0.0%)")
    ax.grid(True, alpha=0.8)
    ax.set_xlabel("Strike Moneyness vs. Forward (%)")
    ax.set_ylabel("Implied Volatility (%)")
    ax.set_title(
        f"SYNTH_IDX Implied Volatility Smile & 25-Delta Skew [{SYNTHETIC_LABEL}]",
        pad=14,
    )

    near_sk = skew_metrics["NEAR"]
    next_sk = skew_metrics["NEXT"]
    callout = (
        "25-Delta Risk Reversal (Put - Call) & Butterfly\n"
        f"NEAR: ATM={near_sk['iv_atm']*100:.2f}% | "
        f"25D Skew={near_sk['skew_25d_vp']:+.2f} vp | "
        f"BF={near_sk['butterfly_25d_vp']:+.2f} vp\n"
        f"NEXT: ATM={next_sk['iv_atm']*100:.2f}% | "
        f"25D Skew={next_sk['skew_25d_vp']:+.2f} vp | "
        f"BF={next_sk['butterfly_25d_vp']:+.2f} vp\n"
        "Diamonds mark interpolated -25D Put & +25D Call strikes"
    )
    ax.text(
        0.98,
        0.96,
        callout,
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=8.8,
        bbox={"boxstyle": "round,pad=0.45", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1"},
    )
    ax.legend(loc="lower left", fontsize=9)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def _plot_gex_and_oi_profile(
    gex_profile: pd.DataFrame,
    gex_summary: dict[str, Any],
    output_path: Path,
) -> None:
    _apply_clean_style()
    fig, (ax_oi, ax_gex) = plt.subplots(
        2, 1, figsize=(11.0, 7.8), dpi=300, sharex=True, gridspec_kw={"height_ratios": [1.0, 1.05]}
    )

    strikes = gex_profile["strike"].to_numpy(dtype=np.float64)
    step = float(np.median(np.diff(strikes))) if len(strikes) > 1 else 100.0
    bar_w = step * 0.36
    fwd = gex_summary["forward_price"]

    # Top panel: Call vs Put Open Interest walls
    ax_oi.bar(
        strikes - bar_w * 0.52,
        gex_profile["call_oi"] / 1000.0,
        width=bar_w,
        color="#2b5c8f",
        alpha=0.9,
        label="Call Open Interest",
    )
    ax_oi.bar(
        strikes + bar_w * 0.52,
        gex_profile["put_oi"] / 1000.0,
        width=bar_w,
        color="#c85a32",
        alpha=0.9,
        label="Put Open Interest",
    )
    ax_oi.axvline(fwd, color="#0f172a", linestyle="--", linewidth=1.3, label=f"Forward ({fwd:,.0f})")
    ax_oi.axvline(
        gex_summary["call_wall_strike"],
        color="#1d4ed8",
        linestyle=":",
        linewidth=1.3,
        label=f"Call Wall ({gex_summary['call_wall_strike']:,.0f})",
    )
    ax_oi.axvline(
        gex_summary["put_wall_strike"],
        color="#b45309",
        linestyle=":",
        linewidth=1.3,
        label=f"Put Wall ({gex_summary['put_wall_strike']:,.0f})",
    )
    max_oi = float(max(gex_profile["call_oi"].max(), gex_profile["put_oi"].max()) / 1000.0)
    ax_oi.set_ylim(0.0, max_oi * 1.24)
    ax_oi.set_ylabel("Open Interest (Thousands)")
    ax_oi.set_title(
        f"SYNTH_IDX Open Interest Walls & Net Gamma Exposure Profile [{SYNTHETIC_LABEL}]",
        pad=12,
    )
    ax_oi.grid(True, alpha=0.8)
    ax_oi.legend(loc="upper left", ncol=2, fontsize=8.5)

    # Bottom panel: Net GEX per 1% move (in millions)
    net_gex_m = gex_profile["net_gex"].to_numpy(dtype=np.float64) / 1e6
    colors = np.where(net_gex_m >= 0.0, "#2e7d5b", "#b83b3b")
    ax_gex.bar(strikes, net_gex_m, width=step * 0.62, color=colors, alpha=0.9)
    ax_gex.axhline(0.0, color="#334155", linewidth=1.0)
    ax_gex.axvline(fwd, color="#0f172a", linestyle="--", linewidth=1.3)

    zg = gex_summary["zero_gamma_level"]
    if math.isfinite(zg):
        ax_gex.axvline(
            zg,
            color="#7c3aed",
            linestyle="-.",
            linewidth=1.3,
            label=f"Zero-Gamma Level ({zg:,.0f})",
        )

    total_m = gex_summary["total_net_gex"] / 1e6
    box_text = (
        f"Regime: {gex_summary['gex_regime']}\n"
        f"Aggregate Net GEX: {total_m:+,.2f}M / 1% move\n"
        f"Proxy: +Call GEX (Long) / -Put GEX (Short)"
    )
    ax_gex.text(
        0.015,
        0.95,
        box_text,
        transform=ax_gex.transAxes,
        ha="left",
        va="top",
        fontsize=8.8,
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1"},
    )
    ax_gex.set_xlabel("Strike Price")
    ax_gex.set_ylabel("Net GEX (Millions / 1% Move)")
    ax_gex.grid(True, alpha=0.8)
    if math.isfinite(zg):
        ax_gex.legend(loc="lower right", fontsize=8.8)

    ax_gex.set_xticks(strikes[::2])
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def _plot_spread_heatmap(heatmap_df: pd.DataFrame, output_path: Path) -> None:
    _apply_clean_style()
    data = heatmap_df.to_numpy(dtype=np.float64)
    n_rows, n_cols = data.shape

    fig, ax = plt.subplots(figsize=(10.5, 6.4), dpi=300)
    vmax = float(np.nanmax([5.5, np.nanpercentile(data, 98)]))
    im = ax.imshow(data, cmap="YlOrRd", aspect="auto", vmin=0.0, vmax=vmax)

    ax.set_xticks(np.arange(n_cols))
    ax.set_xticklabels(list(heatmap_df.columns), rotation=25, ha="right")
    ax.set_yticks(np.arange(n_rows))
    ax.set_yticklabels(list(heatmap_df.index))
    ax.set_xlabel("Trading Session Hour (UTC)")
    ax.set_ylabel("Strike Offset vs. ATM (Moneyness)")
    ax.set_title(
        f"SYNTH_IDX (NEXT) Median Bid-Ask Spread % of Premium [{SYNTHETIC_LABEL}]",
        pad=14,
    )

    thresh = vmax * 0.55
    for i in range(n_rows):
        for j in range(n_cols):
            val = data[i, j]
            if np.isfinite(val):
                txt_color = "#ffffff" if val > thresh else "#0f172a"
                ax.text(
                    j,
                    i,
                    f"{val:.2f}%",
                    ha="center",
                    va="center",
                    color=txt_color,
                    fontsize=8.2,
                    fontweight="normal",
                )

    cbar = fig.colorbar(im, ax=ax, fraction=0.042, pad=0.03)
    cbar.set_label("Median Spread (% of Mid Premium)", fontsize=9.5)

    fig.text(
        0.5,
        0.01,
        "Audit scope: ATM +/- 5 strikes | Illiquidity gate threshold: > 5.00% of premium | Intraday U-shaped widening at session open/close",
        ha="center",
        fontsize=8.3,
        color="#475569",
    )
    fig.tight_layout(rect=[0.0, 0.035, 1.0, 1.0])
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def generate_audit_report(
    cache_dir: Path | str = Path("data/raw"),
    report_path: Path | str = Path("reports/liquidity_greeks_audit.md"),
    figures_dir: Path | str = Path("reports/figures"),
    force_rebuild: bool = False,
) -> dict[str, Any]:
    """Run the full Parquet -> Black-76 Greeks/GEX -> Liquidity Audit pipeline and write outputs."""
    cache_path = Path(cache_dir)
    rep_path = Path(report_path)
    fig_dir = Path(figures_dir)
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    vault = ParquetVault(cache_dir=cache_path)
    t0 = time.perf_counter()
    df, cache_hit = vault.load_or_generate(force_rebuild=force_rebuild)
    load_sec = time.perf_counter() - t0

    parquet_file = cache_path / "synthetic_options_chain.parquet"
    file_kb = parquet_file.stat().st_size / 1024.0
    ram_mb = float(df.memory_usage(deep=True).sum()) / (1024.0 * 1024.0)

    # Vectorized IV recovery & Black-76 Greeks
    t_iv0 = time.perf_counter()
    t_exp = df["dte"].to_numpy(dtype=np.float64) / 365.0
    solved_iv = implied_volatility_black76(
        market_price=df["mid"].to_numpy(dtype=np.float64),
        forward=df["forward_price"].to_numpy(dtype=np.float64),
        strike=df["strike"].to_numpy(dtype=np.float64),
        time_to_expiry=t_exp,
        rate=df["risk_free_rate"].to_numpy(dtype=np.float64),
        option_type=df["option_type"].to_numpy(),
    )
    greeks = black76_greeks(
        forward=df["forward_price"].to_numpy(dtype=np.float64),
        strike=df["strike"].to_numpy(dtype=np.float64),
        time_to_expiry=t_exp,
        rate=df["risk_free_rate"].to_numpy(dtype=np.float64),
        sigma=np.where(np.isfinite(solved_iv), solved_iv, df["true_iv"].to_numpy(dtype=np.float64)),
        option_type=df["option_type"].to_numpy(),
    )
    greeks_sec = time.perf_counter() - t_iv0

    df["iv"] = solved_iv
    df["delta"] = greeks["delta"]
    df["gamma"] = greeks["gamma"]
    df["vega_1pct"] = greeks["vega_1pct"]
    df["theta_daily"] = greeks["theta_daily"]

    valid_iv = np.isfinite(solved_iv)
    iv_conv_pct = float(np.mean(valid_iv) * 100.0)
    iv_rmse_all = float(np.sqrt(np.mean((solved_iv[valid_iv] - df.loc[valid_iv, "true_iv"]) ** 2)))

    # Liquidity Audit & Risk Gates
    gate_cfg = LiquidityGateConfig()
    annotated_df, audit_summary = run_liquidity_audit(df, config=gate_cfg)
    liquid_iv_mask = valid_iv & (~annotated_df["is_illiquid_bar"].to_numpy())
    iv_rmse_liquid = float(
        np.sqrt(
            np.mean(
                (solved_iv[liquid_iv_mask] - annotated_df.loc[liquid_iv_mask, "true_iv"]) ** 2
            )
        )
    )

    # Latest session snapshot analytics for Skew & GEX
    latest_ts = df["timestamp"].max()
    snap = df.loc[df["timestamp"] == latest_ts].copy()

    skew_rows: list[dict[str, Any]] = []
    idx_skew_map: dict[str, dict[str, float]] = {}
    for symbol in ("SYNTH_IDX", "SYNTH_FUT"):
        for bucket in ("NEAR", "NEXT", "FAR"):
            sub = snap.loc[(snap["symbol"] == symbol) & (snap["expiry_bucket"] == bucket)]
            sk = compute_25d_skew(sub)
            if symbol == "SYNTH_IDX" and bucket in ("NEAR", "NEXT"):
                idx_skew_map[bucket] = sk
            skew_rows.append(
                {
                    "symbol": symbol,
                    "expiry_bucket": bucket,
                    "dte": float(sub["dte"].median()),
                    "iv_atm_pct": sk["iv_atm"] * 100.0,
                    "iv_25d_put_pct": sk["iv_25d_put"] * 100.0,
                    "iv_25d_call_pct": sk["iv_25d_call"] * 100.0,
                    "skew_25d_vp": sk["skew_25d_vp"],
                    "butterfly_25d_vp": sk["butterfly_25d_vp"],
                }
            )
    skew_df = pd.DataFrame(skew_rows)

    gex_idx_profile, gex_idx_summary = compute_gex_profile(
        snap.loc[snap["symbol"] == "SYNTH_IDX"]
    )
    _, gex_fut_summary = compute_gex_profile(snap.loc[snap["symbol"] == "SYNTH_FUT"])

    heatmap_df = build_spread_heatmap_matrix(
        annotated_df, symbol="SYNTH_IDX", expiry_bucket="NEXT"
    )

    # Generate the 3 figures
    fig1_path = fig_dir / "iv_smile_and_skew.png"
    fig2_path = fig_dir / "gex_and_oi_profile.png"
    fig3_path = fig_dir / "spread_liquidity_heatmap.png"

    _plot_iv_smile_and_skew(snap.loc[snap["symbol"] == "SYNTH_IDX"], idx_skew_map, fig1_path)
    _plot_gex_and_oi_profile(gex_idx_profile, gex_idx_summary, fig2_path)
    _plot_spread_heatmap(heatmap_df, fig3_path)

    # Format Markdown tables with clean relative links only (no absolute OS paths)
    skew_table = _format_markdown_table(
        skew_df.assign(
            dte=lambda x: x["dte"].map(lambda v: f"{v:.2f}"),
            iv_atm_pct=lambda x: x["iv_atm_pct"].map(lambda v: f"{v:.2f}%"),
            iv_25d_put_pct=lambda x: x["iv_25d_put_pct"].map(lambda v: f"{v:.2f}%"),
            iv_25d_call_pct=lambda x: x["iv_25d_call_pct"].map(lambda v: f"{v:.2f}%"),
            skew_25d_vp=lambda x: x["skew_25d_vp"].map(lambda v: f"{v:+.2f}"),
            butterfly_25d_vp=lambda x: x["butterfly_25d_vp"].map(lambda v: f"{v:+.2f}"),
        ).rename(
            columns={
                "symbol": "Symbol",
                "expiry_bucket": "Expiry",
                "dte": "DTE",
                "iv_atm_pct": "ATM IV",
                "iv_25d_put_pct": "25D Put IV",
                "iv_25d_call_pct": "25D Call IV",
                "skew_25d_vp": "25D Skew (vp)",
                "butterfly_25d_vp": "25D BF (vp)",
            }
        )
    )

    audit_table = _format_markdown_table(
        audit_summary.assign(
            active_bar_density_pct=lambda x: x["active_bar_density_pct"].map(lambda v: f"{v:.1f}%"),
            median_spread_bps=lambda x: x["median_spread_bps"].map(lambda v: f"{v:.2f}"),
            median_spread_pct_premium=lambda x: x["median_spread_pct_premium"].map(
                lambda v: f"{v:.2f}%"
            ),
            p90_spread_pct_premium=lambda x: x["p90_spread_pct_premium"].map(lambda v: f"{v:.2f}%"),
            illiquid_skip_rate_pct=lambda x: x["illiquid_skip_rate_pct"].map(lambda v: f"{v:.1f}%"),
            min_dte=lambda x: x["min_dte"].map(lambda v: f"{v:.2f}"),
            gamma_pin_bar_pct=lambda x: x["gamma_pin_bar_pct"].map(lambda v: f"{v:.1f}%"),
        ).rename(
            columns={
                "symbol": "Symbol",
                "instrument_type": "Instrument",
                "expiry_bucket": "Expiry",
                "atm_pm5_bars": "ATM+/-5 Bars",
                "active_bar_density_pct": "Active Density",
                "median_spread_bps": "Med Spread (bps)",
                "median_spread_pct_premium": "Med Spread (% Prem)",
                "p90_spread_pct_premium": "P90 Spread (% Prem)",
                "illiquid_skip_rate_pct": "Illiquid Skip",
                "min_dte": "Min DTE",
                "t2_risk_flag": "T-2 Flag",
                "expiry_risk_status": "Expiry Gate Status",
                "gamma_pin_bar_pct": "Gamma Pin Bars",
            }
        )
    )

    zg_idx_str = (
        f"{gex_idx_summary['zero_gamma_level']:,.1f}"
        if math.isfinite(gex_idx_summary["zero_gamma_level"])
        else "N/A"
    )
    zg_fut_str = (
        f"{gex_fut_summary['zero_gamma_level']:,.1f}"
        if math.isfinite(gex_fut_summary["zero_gamma_level"])
        else "N/A"
    )

    report_md = f"""# Options Greeks, GEX & Bid-Ask Liquidity Audit Report

> **Dataset Classification:** `{SYNTHETIC_LABEL}` (deterministic synthetic options-on-futures & index option chain).  
> **Educational & Portfolio Notice:** All quotes, volumes, open interest, and exposures are synthetically generated for quantitative engineering demonstration. This report does not constitute financial advice or live trading signals.

---

## 1. Pipeline & Storage Telemetry

| Metric | Value |
| --- | --- |
| Parquet Cache Artifact | `data/raw/synthetic_options_chain.parquet` |
| Cache Hit on Run | `{cache_hit}` |
| Total Quote Rows | `{len(df):,}` |
| Compressed Parquet Size (ZSTD) | `{file_kb:,.1f} KB` |
| In-Memory DataFrame Footprint | `{ram_mb:.2f} MB` |
| Parquet Load / Generate Latency | `{load_sec:.3f} s` |
| Vectorized IV + Greeks Latency | `{greeks_sec:.3f} s` |
| IV Solver Convergence Rate | `{iv_conv_pct:.2f}%` |
| IV Recovery RMSE (All Converged / Liquid Bars) | `{iv_rmse_all:.5f}` / `{iv_rmse_liquid:.5f}` |
| Latest Snapshot Timestamp (UTC) | `{latest_ts.isoformat()}` |

---

## 2. Implied Volatility Smile & 25-Delta Skew

25-delta skew is computed as $\\text{{IV}}_{{25\\Delta\\text{{ Put}}}} - \\text{{IV}}_{{25\\Delta\\text{{ Call}}}}$ in volatility points (vp), and 25-delta butterfly as $\\frac{{1}}{{2}}(\\text{{IV}}_{{25\\Delta\\text{{ Put}}}} + \\text{{IV}}_{{25\\Delta\\text{{ Call}}}}) - \\text{{IV}}_{{\\text{{ATM}}}}$.

{skew_table}

![Implied Volatility Smile and 25-Delta Skew](figures/iv_smile_and_skew.png)

---

## 3. Dealer Net Gamma Exposure (GEX) & OI Walls

> **Modeling Proxy:** Assumes dealers are net long Calls ($+\\Gamma$) and net short Puts ($-\\Gamma$), scaled per 1% underlying forward move: $\\text{{GEX}} = \\pm \\Gamma \\cdot \\text{{OI}} \\cdot \\text{{Multiplier}} \\cdot F^2 \\cdot 0.01$.

| Symbol | Forward | Call Wall Strike (OI) | Put Wall Strike (OI) | Aggregate Net GEX / 1% Move | Zero-Gamma Level | Regime |
| --- | --- | --- | --- | --- | --- | --- |
| `SYNTH_IDX` | `{gex_idx_summary['forward_price']:,.2f}` | `{gex_idx_summary['call_wall_strike']:,.0f}` (`{gex_idx_summary['call_wall_oi']:,.0f}`) | `{gex_idx_summary['put_wall_strike']:,.0f}` (`{gex_idx_summary['put_wall_oi']:,.0f}`) | `{gex_idx_summary['total_net_gex']/1e6:+,.2f}M` | `{zg_idx_str}` | `{gex_idx_summary['gex_regime']}` |
| `SYNTH_FUT` | `{gex_fut_summary['forward_price']:,.2f}` | `{gex_fut_summary['call_wall_strike']:,.0f}` (`{gex_fut_summary['call_wall_oi']:,.0f}`) | `{gex_fut_summary['put_wall_strike']:,.0f}` (`{gex_fut_summary['put_wall_oi']:,.0f}`) | `{gex_fut_summary['total_net_gex']/1e6:+,.2f}M` | `{zg_fut_str}` | `{gex_fut_summary['gex_regime']}` |

![GEX and Open Interest Profile](figures/gex_and_oi_profile.png)

---

## 4. ATM +/- 5 Bid-Ask Liquidity Audit & T-2 Expiry Risk Gates

Liquidity gate thresholds applied across the **ATM ± 5 strikes** execution window:
- **Max Spread (% of Mid Premium):** `{gate_cfg.max_spread_pct_premium:.1f}%`
- **Max Spread (bps of Forward):** `{gate_cfg.max_spread_bps_underlying:.1f} bps`
- **Minimum Bid / Volume:** `{gate_cfg.min_bid:.2f}` / `{gate_cfg.min_volume}`
- **T-2 Expiry Gate:** `dte <= {gate_cfg.t_minus_2_dte_threshold:.1f}` triggers `T-2_DEVOLVEMENT_BLOCK` for futures options and `T-2_GAMMA_PIN_RISK` for index options.

{audit_table}

![Bid-Ask Spread Liquidity Heatmap](figures/spread_liquidity_heatmap.png)

---

## 5. Limitations & Assumptions

1. **Synthetic Data Only:** All bars are generated deterministically via `src/parquet_vault.py` (`SYNTHETIC_DEMO`). Real exchange order books exhibit discontinuous limit-order queue dynamics, auction imbalances, and tick-size constraints not captured here.
2. **Dealer GEX Positioning Proxy:** Standard public GEX conventions assume dealers are long calls and short puts. Actual market-maker inventory depends on customer flow direction and cross-expiry hedging.
3. **Black-76 Framework:** Assumes frictionless European exercise on forwards/futures with deterministic risk-free rate and flat intra-bar volatility.
"""

    rep_path.write_text(report_md, encoding="utf-8")

    return {
        "rows": len(df),
        "cache_hit": cache_hit,
        "parquet_kb": file_kb,
        "ram_mb": ram_mb,
        "iv_convergence_pct": iv_conv_pct,
        "iv_rmse_all": iv_rmse_all,
        "iv_rmse_liquid": iv_rmse_liquid,
        "report_path": str(rep_path),
        "figures": [str(fig1_path), str(fig2_path), str(fig3_path)],
    }


def _format_markdown_table(df: pd.DataFrame) -> str:
    """Render a DataFrame as a clean GitHub-flavored Markdown table without extra dependencies."""
    headers = [str(col) for col in df.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in df.iterrows():
        vals = [str(row[col]) for col in df.columns]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate options Greeks, GEX, and bid-ask liquidity audit report."
    )
    parser.add_argument(
        "--force-rebuild",
        action="store_true",
        help="Regenerate synthetic Parquet cache before computing analytics.",
    )
    args = parser.parse_args()
    stats = generate_audit_report(force_rebuild=args.force_rebuild)
    print(
        f"Audit complete: {stats['rows']:,} rows | "
        f"Parquet={stats['parquet_kb']:.1f} KB | RAM={stats['ram_mb']:.2f} MB | "
        f"IV conv={stats['iv_convergence_pct']:.2f}% | "
        f"Report=reports/liquidity_greeks_audit.md"
    )


if __name__ == "__main__":
    main()
