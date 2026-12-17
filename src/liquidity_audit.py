"""Bid-Ask Spread Liquidity Auditor and T-2 Expiry Risk Gate."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class LiquidityGateConfig:
    """Configurable thresholds for ATM +/- N spread auditing and expiry risk gates."""

    atm_strike_window: int = 5
    max_spread_pct_premium: float = 5.0
    max_spread_bps_underlying: float = 50.0
    min_bid: float = 0.05
    min_volume: int = 1
    t_minus_2_dte_threshold: float = 2.0
    atm_gamma_pin_moneyness_pct: float = 2.0


def annotate_moneyness_and_liquidity(
    df: pd.DataFrame,
    config: LiquidityGateConfig = LiquidityGateConfig(),
) -> pd.DataFrame:
    """Annotate each option quote bar with ATM strike offsets, spread metrics, and risk flags."""
    required = {
        "timestamp",
        "symbol",
        "instrument_type",
        "expiry_bucket",
        "dte",
        "strike",
        "option_type",
        "forward_price",
        "bid",
        "ask",
        "mid",
        "volume",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns for liquidity audit: {sorted(missing)}")
    if df.empty:
        raise ValueError("Cannot audit liquidity on an empty DataFrame.")

    out = df.copy()
    out["moneyness_pct"] = (out["strike"] / out["forward_price"] - 1.0) * 100.0

    # Determine ATM strike per (symbol, expiry_bucket, timestamp) and rank integer strike offsets
    group_keys = ["symbol", "expiry_bucket", "timestamp"]
    strike_grid = (
        out[group_keys + ["strike", "forward_price"]]
        .drop_duplicates(subset=group_keys + ["strike"])
        .sort_values(group_keys + ["strike"])
        .reset_index(drop=True)
    )
    strike_grid["_abs_diff"] = (strike_grid["strike"] - strike_grid["forward_price"]).abs()
    strike_grid["_rank"] = strike_grid.groupby(group_keys).cumcount()

    atm_ranks = (
        strike_grid.sort_values(group_keys + ["_abs_diff", "strike"])
        .drop_duplicates(subset=group_keys)
        .loc[:, group_keys + ["_rank", "strike"]]
        .rename(columns={"_rank": "_atm_rank", "strike": "atm_strike"})
    )
    strike_grid = strike_grid.merge(atm_ranks, on=group_keys, how="left")
    strike_grid["strike_offset"] = (strike_grid["_rank"] - strike_grid["_atm_rank"]).astype(
        np.int64
    )

    out = out.merge(
        strike_grid[group_keys + ["strike", "atm_strike", "strike_offset"]],
        on=group_keys + ["strike"],
        how="left",
    )
    out["in_atm_window"] = out["strike_offset"].abs() <= config.atm_strike_window

    out["spread"] = out["ask"] - out["bid"]
    out["spread_pct_premium"] = np.where(
        out["mid"] > 0.0,
        (out["spread"] / out["mid"]) * 100.0,
        np.inf,
    )
    out["spread_bps_underlying"] = (out["spread"] / out["forward_price"]) * 10000.0
    out["session_hour"] = pd.to_datetime(out["timestamp"], utc=True).dt.hour

    out["is_active_bar"] = (out["volume"] > 0) & (out["bid"] > 0.0) & (out["ask"] > out["bid"])
    out["is_illiquid_bar"] = (
        (out["bid"] < config.min_bid)
        | (out["ask"] <= out["bid"])
        | (out["volume"] < config.min_volume)
        | (out["spread_pct_premium"] > config.max_spread_pct_premium)
        | (out["spread_bps_underlying"] > config.max_spread_bps_underlying)
    )

    out["t2_risk_flag"] = out["dte"] <= config.t_minus_2_dte_threshold
    is_fut = out["instrument_type"] == "FUTURES_OPTION"
    out["expiry_risk_status"] = np.where(
        ~out["t2_risk_flag"],
        "NORMAL",
        np.where(is_fut, "T-2_DEVOLVEMENT_BLOCK", "T-2_GAMMA_PIN_RISK"),
    )
    out["high_gamma_pin_flag"] = out["t2_risk_flag"] & (
        out["moneyness_pct"].abs() <= config.atm_gamma_pin_moneyness_pct
    )
    return out


def run_liquidity_audit(
    df: pd.DataFrame,
    config: LiquidityGateConfig = LiquidityGateConfig(),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run ATM +/- N liquidity audit and T-2 expiry risk summary across expiries."""
    annotated = annotate_moneyness_and_liquidity(df, config=config)
    atm_df = annotated.loc[annotated["in_atm_window"]].copy()

    if atm_df.empty:
        raise ValueError("No option bars fall inside the configured ATM strike window.")

    rows: list[dict[str, object]] = []
    grouped = atm_df.groupby(["symbol", "instrument_type", "expiry_bucket"], sort=False)
    for (symbol, inst_type, bucket), grp in grouped:
        finite_pct = grp["spread_pct_premium"].replace([np.inf, -np.inf], np.nan).dropna()
        finite_bps = grp["spread_bps_underlying"].replace([np.inf, -np.inf], np.nan).dropna()

        min_dte = float(grp["dte"].min())
        t2_flag = bool(grp["t2_risk_flag"].any())
        if not t2_flag:
            risk_status = "NORMAL"
        elif inst_type == "FUTURES_OPTION":
            risk_status = "T-2_DEVOLVEMENT_BLOCK"
        else:
            risk_status = "T-2_GAMMA_PIN_RISK"

        rows.append(
            {
                "symbol": symbol,
                "instrument_type": inst_type,
                "expiry_bucket": bucket,
                "atm_pm5_bars": int(len(grp)),
                "active_bar_density_pct": float(grp["is_active_bar"].mean() * 100.0),
                "median_spread_bps": float(finite_bps.median()) if not finite_bps.empty else np.nan,
                "median_spread_pct_premium": (
                    float(finite_pct.median()) if not finite_pct.empty else np.nan
                ),
                "p90_spread_pct_premium": (
                    float(finite_pct.quantile(0.90)) if not finite_pct.empty else np.nan
                ),
                "illiquid_skip_rate_pct": float(grp["is_illiquid_bar"].mean() * 100.0),
                "min_dte": min_dte,
                "t2_risk_flag": t2_flag,
                "expiry_risk_status": risk_status,
                "gamma_pin_bar_pct": float(grp["high_gamma_pin_flag"].mean() * 100.0),
            }
        )

    summary = (
        pd.DataFrame(rows)
        .sort_values(["symbol", "min_dte"])
        .reset_index(drop=True)
    )
    return annotated, summary


def build_spread_heatmap_matrix(
    annotated_df: pd.DataFrame,
    symbol: str = "SYNTH_IDX",
    expiry_bucket: str = "NEXT",
) -> pd.DataFrame:
    """Build median spread (% of premium) matrix indexed by ATM +/- 5 offset vs UTC hour."""
    sub = annotated_df.loc[
        (annotated_df["symbol"] == symbol)
        & (annotated_df["expiry_bucket"] == expiry_bucket)
        & (annotated_df["in_atm_window"])
    ].copy()
    if sub.empty:
        raise ValueError(
            f"No ATM-window records found for symbol='{symbol}', expiry_bucket='{expiry_bucket}'."
        )

    sub["spread_pct_clean"] = sub["spread_pct_premium"].replace([np.inf, -np.inf], np.nan)

    pivot = sub.pivot_table(
        index="strike_offset",
        columns="session_hour",
        values="spread_pct_clean",
        aggfunc="median",
    ).sort_index()

    offset_mny = sub.groupby("strike_offset")["moneyness_pct"].median().to_dict()
    pivot.index = [
        f"ATM{off:+d} ({offset_mny[off]:+.1f}%)" if off != 0 else f"ATM ({offset_mny[off]:+.1f}%)"
        for off in pivot.index
    ]
    pivot.columns = [f"{int(h):02d}:00 UTC" for h in pivot.columns]
    return pivot
