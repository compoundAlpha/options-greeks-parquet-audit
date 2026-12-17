"""Unit and integration tests for Black-76 Greeks, Parquet vault, and liquidity audit."""

from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src.black76_greeks import (
    black76_greeks,
    black76_price,
    compute_25d_skew,
    compute_gex_profile,
    implied_volatility_black76,
)
from src.generate_report import generate_audit_report
from src.liquidity_audit import (
    LiquidityGateConfig,
    annotate_moneyness_and_liquidity,
    run_liquidity_audit,
)
from src.parquet_vault import (
    PARQUET_SCHEMA,
    SYNTHETIC_LABEL,
    ParquetVault,
    generate_synthetic_options_chain,
    validate_parquet_schema,
)


def test_black76_put_call_parity() -> None:
    forwards = np.array([100.0, 2400.0, 22500.0, 22500.0])
    strikes = np.array([95.0, 2500.0, 21800.0, 23200.0])
    t_exp = np.array([0.05, 0.25, 0.01, 0.50])
    rates = np.array([0.04, 0.05, 0.045, 0.03])
    sigmas = np.array([0.22, 0.30, 0.18, 0.25])

    calls = black76_price(forwards, strikes, t_exp, rates, sigmas, "C")
    puts = black76_price(forwards, strikes, t_exp, rates, sigmas, "P")
    lhs = calls - puts
    rhs = np.exp(-rates * t_exp) * (forwards - strikes)
    np.testing.assert_allclose(lhs, rhs, rtol=0.0, atol=1e-10)


def test_implied_volatility_round_trip_newton_and_brent() -> None:
    forwards = np.array([100.0, 100.0, 100.0, 100.0, 22500.0, 22500.0])
    strikes = np.array([75.0, 100.0, 130.0, 145.0, 21500.0, 23600.0])
    t_exp = np.array([0.10, 0.25, 0.04, 0.02, 0.04, 0.04])
    rates = np.full(6, 0.045)
    true_sigmas = np.array([0.28, 0.18, 0.35, 0.45, 0.22, 0.16])
    opt_types = np.array(["P", "C", "C", "C", "P", "C"])

    prices = black76_price(forwards, strikes, t_exp, rates, true_sigmas, opt_types)
    recovered = implied_volatility_black76(prices, forwards, strikes, t_exp, rates, opt_types)

    assert np.all(np.isfinite(recovered))
    np.testing.assert_allclose(recovered, true_sigmas, rtol=0.0, atol=1e-6)


def test_implied_volatility_handles_arbitrage_and_expiry_gracefully() -> None:
    forwards = np.array([100.0, 100.0, 100.0, 100.0])
    strikes = np.array([90.0, 100.0, 100.0, 100.0])
    t_exp = np.array([0.25, 0.25, 0.0, 0.25])
    rates = np.full(4, 0.05)
    opt_types = np.array(["C", "C", "C", "P"])
    # Below discounted intrinsic, above upper bound, expired, negative price
    bad_prices = np.array([5.0, 105.0, 2.0, -0.5])

    iv = implied_volatility_black76(bad_prices, forwards, strikes, t_exp, rates, opt_types)
    assert np.all(np.isnan(iv))


def test_greek_bounds_and_delta_parity() -> None:
    forwards = np.array([22500.0, 22500.0, 22500.0])
    strikes = np.array([21800.0, 22500.0, 23200.0])
    t_exp = np.array([16.0 / 365.0] * 3)
    rates = np.full(3, 0.045)
    sigmas = np.array([0.20, 0.17, 0.15])

    g_c = black76_greeks(forwards, strikes, t_exp, rates, sigmas, "C")
    g_p = black76_greeks(forwards, strikes, t_exp, rates, sigmas, "P")
    disc = np.exp(-rates * t_exp)

    assert np.all((g_c["delta"] >= 0.0) & (g_c["delta"] <= disc))
    assert np.all((g_p["delta"] <= 0.0) & (g_p["delta"] >= -disc))
    np.testing.assert_allclose(g_c["delta"] - g_p["delta"], disc, atol=1e-12)


def test_gamma_vega_non_negative_and_call_put_equal() -> None:
    f, k, t, r, s = 2400.0, np.array([2300.0, 2400.0, 2500.0]), 0.1, 0.04, 0.25
    g_c = black76_greeks(f, k, t, r, s, "C")
    g_p = black76_greeks(f, k, t, r, s, "P")

    assert np.all(g_c["gamma"] > 0.0)
    assert np.all(g_c["vega"] > 0.0)
    np.testing.assert_allclose(g_c["gamma"], g_p["gamma"], atol=1e-12)
    np.testing.assert_allclose(g_c["vega"], g_p["vega"], atol=1e-12)


def test_analytical_greeks_match_finite_differences() -> None:
    f, k, t, r, s = 22500.0, 22300.0, 0.08, 0.045, 0.19
    for opt in ("C", "P"):
        g = black76_greeks(f, k, t, r, s, opt)
        df = 0.05
        ds = 1e-4
        dt = 1e-5

        fd_delta = (
            black76_price(f + df, k, t, r, s, opt) - black76_price(f - df, k, t, r, s, opt)
        ) / (2.0 * df)
        fd_gamma = (
            black76_price(f + df, k, t, r, s, opt)
            - 2.0 * black76_price(f, k, t, r, s, opt)
            + black76_price(f - df, k, t, r, s, opt)
        ) / (df**2)
        fd_vega = (
            black76_price(f, k, t, r, s + ds, opt) - black76_price(f, k, t, r, s - ds, opt)
        ) / (2.0 * ds)
        fd_theta = -(
            black76_price(f, k, t + dt, r, s, opt) - black76_price(f, k, t - dt, r, s, opt)
        ) / (2.0 * dt)

        np.testing.assert_allclose(g["delta"], fd_delta, rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(g["gamma"], fd_gamma, rtol=1e-4, atol=1e-7)
        np.testing.assert_allclose(g["vega"], fd_vega, rtol=1e-6, atol=1e-5)
        np.testing.assert_allclose(g["theta"], fd_theta, rtol=1e-5, atol=1e-4)


def test_25d_skew_and_butterfly_calculation() -> None:
    fwd = 100.0
    strikes = np.linspace(88.0, 112.0, 13)
    t_exp = 30.0 / 365.0
    rate = 0.04
    # Asymmetric downside skew: higher IV at low strikes
    ivs = 0.20 - 0.8 * np.log(strikes / fwd) + 2.5 * (np.log(strikes / fwd) ** 2)

    rows = []
    for k, sig in zip(strikes, ivs):
        for opt in ("C", "P"):
            g = black76_greeks(fwd, k, t_exp, rate, sig, opt)
            rows.append(
                {
                    "strike": k,
                    "option_type": opt,
                    "delta": float(g["delta"]),
                    "iv": float(sig),
                    "forward_price": fwd,
                }
            )
    skew = compute_25d_skew(pd.DataFrame(rows))
    assert np.isfinite(skew["skew_25d"])
    assert skew["iv_25d_put"] > skew["iv_25d_call"]
    assert skew["skew_25d_vp"] > 5.0
    assert skew["butterfly_25d_vp"] > 0.0


def test_gex_profile_signs_and_oi_walls() -> None:
    df = pd.DataFrame(
        [
            {"strike": 95.0, "option_type": "P", "gamma": 0.04, "open_interest": 5000, "forward_price": 100.0, "contract_multiplier": 100.0},
            {"strike": 95.0, "option_type": "C", "gamma": 0.04, "open_interest": 500, "forward_price": 100.0, "contract_multiplier": 100.0},
            {"strike": 100.0, "option_type": "P", "gamma": 0.06, "open_interest": 1200, "forward_price": 100.0, "contract_multiplier": 100.0},
            {"strike": 100.0, "option_type": "C", "gamma": 0.06, "open_interest": 1500, "forward_price": 100.0, "contract_multiplier": 100.0},
            {"strike": 105.0, "option_type": "P", "gamma": 0.03, "open_interest": 400, "forward_price": 100.0, "contract_multiplier": 100.0},
            {"strike": 105.0, "option_type": "C", "gamma": 0.03, "open_interest": 8000, "forward_price": 100.0, "contract_multiplier": 100.0},
        ]
    )
    profile, summary = compute_gex_profile(df)
    assert summary["put_wall_strike"] == 95.0
    assert summary["call_wall_strike"] == 105.0
    assert profile.loc[profile["strike"] == 95.0, "net_gex"].iloc[0] < 0.0
    assert profile.loc[profile["strike"] == 105.0, "net_gex"].iloc[0] > 0.0
    assert np.isfinite(summary["zero_gamma_level"])
    assert 95.0 <= summary["zero_gamma_level"] <= 105.0


def test_parquet_vault_schema_utc_metadata_and_synthetic_label(tmp_path: Path) -> None:
    vault = ParquetVault(cache_dir=tmp_path)
    df, cache_hit = vault.load_or_generate()
    assert cache_hit is False
    assert set(df["data_source"].unique()) == {SYNTHETIC_LABEL}
    assert str(df["timestamp"].dt.tz) == "UTC"
    assert str(df["expiry"].dt.tz) == "UTC"

    parquet_path = tmp_path / "synthetic_options_chain.parquet"
    meta = pq.read_metadata(parquet_path)
    assert meta.metadata[b"dataset_origin"].decode("utf-8") == SYNTHETIC_LABEL
    assert meta.row_group(0).column(0).compression == "ZSTD"


def test_parquet_vault_cache_first_and_column_projection(tmp_path: Path) -> None:
    vault = ParquetVault(cache_dir=tmp_path)
    df1, hit1 = vault.load_or_generate()
    assert hit1 is False

    parquet_path = tmp_path / "synthetic_options_chain.parquet"
    mtime_before = parquet_path.stat().st_mtime_ns
    time.sleep(0.02)

    df2, hit2 = vault.load_or_generate(
        columns=["timestamp", "symbol", "strike", "option_type", "mid", "data_source"]
    )
    mtime_after = parquet_path.stat().st_mtime_ns

    assert hit2 is True
    assert mtime_before == mtime_after
    assert len(df2) == len(df1)
    assert list(df2.columns) == ["timestamp", "symbol", "strike", "option_type", "mid", "data_source"]


def test_parquet_schema_validation_rejects_bad_inputs() -> None:
    df = generate_synthetic_options_chain(seed=7).head(10).copy()

    # Crossed quote (ask < bid)
    bad_quotes = df.copy()
    bad_quotes.loc[0, "bid"] = 200.0
    bad_quotes.loc[0, "ask"] = 199.0
    with pytest.raises(ValueError, match="Quote invariant"):
        validate_parquet_schema(pa.Table.from_pandas(bad_quotes, schema=PARQUET_SCHEMA, preserve_index=False))

    # Non-SYNTHETIC_DEMO label
    bad_src = df.copy()
    bad_src.loc[0, "data_source"] = "LIVE_BROKER"
    with pytest.raises(ValueError, match="Invalid data_source"):
        validate_parquet_schema(pa.Table.from_pandas(bad_src, schema=PARQUET_SCHEMA, preserve_index=False))

    # Naive timestamp (no UTC tz)
    naive = df.copy()
    naive["timestamp"] = naive["timestamp"].dt.tz_localize(None)
    with pytest.raises(ValueError, match="Arrow type"):
        validate_parquet_schema(pa.Table.from_pandas(naive, preserve_index=False))


def test_liquidity_audit_atm_window_spread_and_skip_rate() -> None:
    ts = pd.Timestamp("2026-06-15 15:00:00", tz="UTC")
    # 13 strikes centered at 100 -> offsets -6..+6; ATM +/- 5 excludes 94 and 106
    strikes = np.arange(94.0, 107.0, 1.0)
    rows = []
    for k in strikes:
        is_illiquid = k == 105.0  # inside ATM +/- 5, wide spread & zero volume
        bid = 10.0 if not is_illiquid else 9.0
        ask = 10.1 if not is_illiquid else 11.0  # 1% spread vs 20% spread
        vol = 20 if not is_illiquid else 0
        rows.append(
            {
                "timestamp": ts,
                "symbol": "TEST_IDX",
                "instrument_type": "INDEX_OPTION",
                "expiry_bucket": "NEXT",
                "dte": 15.0,
                "strike": k,
                "option_type": "C",
                "forward_price": 100.0,
                "bid": bid,
                "ask": ask,
                "mid": 0.5 * (bid + ask),
                "volume": vol,
            }
        )
    # Add wide bar outside ATM +/- 5 (at strike 94) that must NOT affect ATM +/- 5 stats
    df_in = pd.DataFrame(rows)
    df_in.loc[df_in["strike"] == 94.0, ["bid", "ask", "mid", "volume"]] = [1.0, 5.0, 3.0, 0]

    _, summary = run_liquidity_audit(df_in, config=LiquidityGateConfig())
    row = summary.iloc[0]
    assert row["atm_pm5_bars"] == 11
    # 10 active out of 11 inside ATM +/- 5
    np.testing.assert_allclose(row["active_bar_density_pct"], 10.0 / 11.0 * 100.0, atol=1e-6)
    np.testing.assert_allclose(row["illiquid_skip_rate_pct"], 1.0 / 11.0 * 100.0, atol=1e-6)
    # Median spread: 10 bars at 0.1 / 100 = 10 bps, 1 bar at 200 bps -> median 10 bps
    np.testing.assert_allclose(row["median_spread_bps"], 10.0, atol=1e-6)
    np.testing.assert_allclose(row["median_spread_pct_premium"], (0.1 / 10.05) * 100.0, atol=1e-6)


def test_t2_expiry_devolvement_and_gamma_pin_flags() -> None:
    ts = pd.Timestamp("2026-06-15 16:00:00", tz="UTC")
    df_in = pd.DataFrame(
        [
            {
                "timestamp": ts,
                "symbol": "SYNTH_FUT",
                "instrument_type": "FUTURES_OPTION",
                "expiry_bucket": "NEAR",
                "dte": 1.8,
                "strike": 2400.0,
                "option_type": "C",
                "forward_price": 2400.0,
                "bid": 20.0,
                "ask": 20.2,
                "mid": 20.1,
                "volume": 50,
            },
            {
                "timestamp": ts,
                "symbol": "SYNTH_IDX",
                "instrument_type": "INDEX_OPTION",
                "expiry_bucket": "NEAR",
                "dte": 1.8,
                "strike": 22500.0,
                "option_type": "P",
                "forward_price": 22500.0,
                "bid": 110.0,
                "ask": 111.0,
                "mid": 110.5,
                "volume": 80,
            },
            {
                "timestamp": ts,
                "symbol": "SYNTH_IDX",
                "instrument_type": "INDEX_OPTION",
                "expiry_bucket": "NEXT",
                "dte": 15.8,
                "strike": 22500.0,
                "option_type": "C",
                "forward_price": 22500.0,
                "bid": 300.0,
                "ask": 302.0,
                "mid": 301.0,
                "volume": 100,
            },
        ]
    )

    annotated, summary = run_liquidity_audit(df_in)
    assert set(annotated.loc[annotated["symbol"] == "SYNTH_FUT", "expiry_risk_status"]) == {
        "T-2_DEVOLVEMENT_BLOCK"
    }
    near_idx = annotated.loc[
        (annotated["symbol"] == "SYNTH_IDX") & (annotated["expiry_bucket"] == "NEAR")
    ]
    assert set(near_idx["expiry_risk_status"]) == {"T-2_GAMMA_PIN_RISK"}
    assert bool(near_idx["high_gamma_pin_flag"].all()) is True

    next_idx_row = summary.loc[
        (summary["symbol"] == "SYNTH_IDX") & (summary["expiry_bucket"] == "NEXT")
    ].iloc[0]
    assert bool(next_idx_row["t2_risk_flag"]) is False
    assert next_idx_row["expiry_risk_status"] == "NORMAL"


def test_end_to_end_report_generation_public_safe(tmp_path: Path) -> None:
    cache_dir = tmp_path / "data" / "raw"
    report_path = tmp_path / "reports" / "liquidity_greeks_audit.md"
    figures_dir = tmp_path / "reports" / "figures"

    stats = generate_audit_report(
        cache_dir=cache_dir,
        report_path=report_path,
        figures_dir=figures_dir,
        force_rebuild=True,
    )
    assert stats["rows"] > 10000
    assert stats["iv_convergence_pct"] > 99.0
    assert report_path.exists()
    for fname in (
        "iv_smile_and_skew.png",
        "gex_and_oi_profile.png",
        "spread_liquidity_heatmap.png",
    ):
        fpath = figures_dir / fname
        assert fpath.exists()
        assert fpath.stat().st_size > 10_000

    md_text = report_path.read_text(encoding="utf-8")
    assert SYNTHETIC_LABEL in md_text
    assert "figures/iv_smile_and_skew.png" in md_text
    assert "figures/gex_and_oi_profile.png" in md_text
    assert "figures/spread_liquidity_heatmap.png" in md_text
    # Guard against leaking local machine username or absolute home paths
    assert "C:\\Users" not in md_text
    assert "/Users/" not in md_text
    assert (os.environ.get("USER") or os.environ.get("USERNAME") or "") not in md_text
