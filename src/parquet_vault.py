"""Compressed Apache Parquet vault and deterministic synthetic options-chain generator."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.black76_greeks import black76_price

SYNTHETIC_LABEL = "SYNTHETIC_DEMO"
SCHEMA_VERSION = "1.0.0"

PARQUET_SCHEMA = pa.schema(
    [
        pa.field("timestamp", pa.timestamp("us", tz="UTC"), nullable=False),
        pa.field("symbol", pa.string(), nullable=False),
        pa.field("instrument_type", pa.string(), nullable=False),
        pa.field("expiry", pa.timestamp("us", tz="UTC"), nullable=False),
        pa.field("expiry_bucket", pa.string(), nullable=False),
        pa.field("dte", pa.float64(), nullable=False),
        pa.field("strike", pa.float64(), nullable=False),
        pa.field("option_type", pa.string(), nullable=False),
        pa.field("forward_price", pa.float64(), nullable=False),
        pa.field("risk_free_rate", pa.float64(), nullable=False),
        pa.field("contract_multiplier", pa.float64(), nullable=False),
        pa.field("bid", pa.float64(), nullable=False),
        pa.field("ask", pa.float64(), nullable=False),
        pa.field("mid", pa.float64(), nullable=False),
        pa.field("volume", pa.int64(), nullable=False),
        pa.field("open_interest", pa.int64(), nullable=False),
        pa.field("true_iv", pa.float64(), nullable=False),
        pa.field("data_source", pa.string(), nullable=False),
    ]
)

_EXPECTED_TYPES: dict[str, pa.DataType] = {
    field.name: field.type for field in PARQUET_SCHEMA
}


def validate_parquet_schema(
    table: pa.Table,
    required_columns: list[str] | None = None,
) -> None:
    """Validate Arrow schema types, UTC timestamps, nulls, and domain invariants."""
    if table.num_rows == 0:
        raise ValueError("Parquet table is empty.")

    expected_cols = (
        list(PARQUET_SCHEMA.names) if required_columns is None else list(required_columns)
    )
    missing = [col for col in expected_cols if col not in table.column_names]
    if missing:
        raise ValueError(f"Missing required Parquet columns: {missing}")

    if required_columns is None and table.column_names != list(PARQUET_SCHEMA.names):
        raise ValueError(
            f"Parquet column order/set mismatch. Expected {PARQUET_SCHEMA.names}, "
            f"got {table.column_names}"
        )

    for col in expected_cols:
        field = table.schema.field(col)
        expected_type = _EXPECTED_TYPES.get(col)
        if expected_type is not None and not field.type.equals(expected_type):
            raise ValueError(
                f"Column '{col}' has Arrow type {field.type}, expected {expected_type}."
            )
        if table[col].null_count > 0:
            raise ValueError(f"Column '{col}' contains {table[col].null_count} null values.")

    if "data_source" in table.column_names:
        sources = set(table["data_source"].to_pylist())
        if sources != {SYNTHETIC_LABEL}:
            raise ValueError(
                f"Invalid data_source values {sorted(sources)}; expected only '{SYNTHETIC_LABEL}'."
            )

    if "option_type" in table.column_names:
        opt_types = set(table["option_type"].to_pylist())
        if not opt_types.issubset({"C", "P"}):
            raise ValueError(f"Invalid option_type values: {sorted(opt_types)}")

    if "strike" in table.column_names:
        if np.any(table["strike"].to_numpy() <= 0.0):
            raise ValueError("All strike prices must be strictly positive.")

    if "forward_price" in table.column_names:
        if np.any(table["forward_price"].to_numpy() <= 0.0):
            raise ValueError("All forward_price values must be strictly positive.")

    if "dte" in table.column_names:
        if np.any(table["dte"].to_numpy() < 0.0):
            raise ValueError("DTE values must be non-negative.")

    if {"bid", "ask"}.issubset(table.column_names):
        bids = table["bid"].to_numpy()
        asks = table["ask"].to_numpy()
        if np.any(bids < 0.0) or np.any(asks < bids):
            raise ValueError("Quote invariant violated: require 0 <= bid <= ask.")

    if "volume" in table.column_names:
        if np.any(table["volume"].to_numpy() < 0):
            raise ValueError("Volume values must be non-negative.")

    if "open_interest" in table.column_names:
        if np.any(table["open_interest"].to_numpy() < 0):
            raise ValueError("Open interest values must be non-negative.")


@dataclass(frozen=True)
class _SyntheticInstrumentSpec:
    symbol: str
    instrument_type: str
    base_forward: float
    strike_step: float
    contract_multiplier: float
    risk_free_rate: float
    base_atm_iv: float
    skew_slope: float
    smile_convexity: float
    term_slope: float
    oi_scale: float


_INSTRUMENT_SPECS = (
    _SyntheticInstrumentSpec(
        symbol="SYNTH_IDX",
        instrument_type="INDEX_OPTION",
        base_forward=22500.0,
        strike_step=100.0,
        contract_multiplier=50.0,
        risk_free_rate=0.045,
        base_atm_iv=0.165,
        skew_slope=-0.85,
        smile_convexity=3.20,
        term_slope=0.014,
        oi_scale=12000.0,
    ),
    _SyntheticInstrumentSpec(
        symbol="SYNTH_FUT",
        instrument_type="FUTURES_OPTION",
        base_forward=2400.0,
        strike_step=25.0,
        contract_multiplier=100.0,
        risk_free_rate=0.045,
        base_atm_iv=0.235,
        skew_slope=-0.35,
        smile_convexity=4.10,
        term_slope=-0.010,
        oi_scale=8500.0,
    ),
)

_EXPIRY_DEFS = (
    ("NEAR", 2.0),
    ("NEXT", 16.0),
    ("FAR", 37.0),
)


def generate_synthetic_options_chain(seed: int = 42) -> pd.DataFrame:
    """Generate a deterministic, multi-expiry synthetic options chain (SYNTHETIC_DEMO).

    Produces 5-minute intraday snapshots over a 6.5-hour UTC session across two
    synthetic instruments (index options and futures options), 3 expiries (NEAR=2 DTE,
    NEXT=16 DTE, FAR=37 DTE), and 17 strikes centered on ATM.
    """
    rng = np.random.default_rng(seed)
    session_start = pd.Timestamp("2026-06-15 13:30:00", tz="UTC")
    timestamps = pd.date_range(session_start, periods=78, freq="5min", tz="UTC")
    n_bars = len(timestamps)
    strike_offsets = np.arange(-11, 12, dtype=np.float64)

    chunks: list[pd.DataFrame] = []

    for spec in _INSTRUMENT_SPECS:
        # Intraday forward path (mean-reverting random walk around base_forward)
        innovations = rng.normal(0.0, 0.0011, size=n_bars)
        fwd_path = np.empty(n_bars, dtype=np.float64)
        fwd_path[0] = spec.base_forward
        for idx in range(1, n_bars):
            drift = -0.04 * (fwd_path[idx - 1] - spec.base_forward)
            fwd_path[idx] = fwd_path[idx - 1] + drift + spec.base_forward * innovations[idx]

        atm_center = round(spec.base_forward / spec.strike_step) * spec.strike_step
        strikes = atm_center + strike_offsets * spec.strike_step

        # Session hour U-shaped intraday liquidity factor (wider spreads at open/close)
        bar_pos = np.linspace(-1.0, 1.0, n_bars)
        intraday_spread_mult = 1.0 + 0.95 * (bar_pos**4) + 0.35 * (bar_pos**2)

        for bucket, start_dte in _EXPIRY_DEFS:
            expiry_ts = session_start + pd.to_timedelta(start_dte, unit="D")
            dte_arr = (expiry_ts - timestamps).total_seconds().to_numpy() / 86400.0
            t_arr = dte_arr / 365.0

            # Build Cartesian product: (bar, strike, option_type)
            n_k = len(strikes)
            bar_idx = np.repeat(np.arange(n_bars), n_k * 2)
            k_grid = np.tile(np.repeat(strikes, 2), n_bars)
            opt_grid = np.tile(np.array(["C", "P"]), n_bars * n_k)

            ts_col = timestamps[bar_idx]
            fwd_col = fwd_path[bar_idx]
            dte_col = dte_arr[bar_idx]
            t_col = t_arr[bar_idx]
            spread_u = intraday_spread_mult[bar_idx]

            log_m = np.log(k_grid / fwd_col)
            term_adj = spec.term_slope * np.log(max(start_dte, 1.0) / 16.0)
            # Downside put skew + quadratic smile curvature + slight intraday vol ripple
            vol_ripple = 0.004 * np.sin(2.0 * np.pi * bar_idx / n_bars)
            true_iv = (
                spec.base_atm_iv
                + term_adj
                + vol_ripple
                + spec.skew_slope * log_m
                + spec.smile_convexity * (log_m**2)
            )
            # Subtle put-wing extra demand on NEAR/NEXT equity index
            if spec.symbol == "SYNTH_IDX":
                true_iv = true_iv + np.where(log_m < 0.0, 0.25 * (-log_m), 0.0)
            true_iv = np.clip(true_iv, 0.06, 1.25)

            theo_px = black76_price(
                fwd_col,
                k_grid,
                t_col,
                spec.risk_free_rate,
                true_iv,
                opt_grid,
            )

            # Relative bid-ask spread rises in OTM wings and at session edges
            abs_m_pct = np.abs(k_grid / fwd_col - 1.0) * 100.0
            base_rel_spread = 0.007 + 0.0042 * (abs_m_pct**1.35)
            if bucket == "NEAR":
                base_rel_spread *= 1.18
            elif bucket == "FAR":
                base_rel_spread *= 1.25

            noise = rng.uniform(0.88, 1.14, size=len(theo_px))
            rel_spread = base_rel_spread * spread_u * noise
            half_spread = np.maximum(0.015, 0.5 * theo_px * rel_spread)

            # Inject realistic wing/edge illiquidity spikes so audit gates trigger meaningfully
            wing_illiquid_mask = (abs_m_pct > 2.6) & (rng.random(len(theo_px)) < 0.22)
            half_spread = np.where(wing_illiquid_mask, half_spread * 2.8, half_spread)

            bid = np.round(np.maximum(0.0, theo_px - half_spread), 2)
            disc = np.exp(-spec.risk_free_rate * t_col)
            intrinsic = disc * np.where(
                opt_grid == "C",
                np.maximum(fwd_col - k_grid, 0.0),
                np.maximum(k_grid - fwd_col, 0.0),
            )
            min_ask_arb = np.ceil((2.0 * intrinsic - bid + 0.02) * 100.0) / 100.0
            ask = np.round(np.maximum(np.maximum(bid + 0.01, theo_px + half_spread), min_ask_arb), 2)
            mid = np.round(0.5 * (bid + ask), 4)

            # Volume concentrated near ATM & open/close; deep wings can have zero-volume bars
            atm_decay = np.exp(-0.45 * (abs_m_pct**1.4))
            expected_vol = (180.0 if bucket != "FAR" else 90.0) * atm_decay * (
                1.0 + 0.4 * (bar_pos[bar_idx] ** 2)
            )
            volume = rng.poisson(np.maximum(expected_vol, 0.25)).astype(np.int64)
            quiet_mask = (abs_m_pct > 2.2) & (rng.random(len(theo_px)) < 0.16)
            volume = np.where(quiet_mask, 0, volume).astype(np.int64)

            # Open interest structure with realistic Put/Call walls around +/- 2% to 3%
            oi_decay = np.exp(-0.18 * (abs_m_pct**1.2))
            if spec.symbol == "SYNTH_IDX":
                put_wall = np.exp(-((k_grid - (atm_center - 4.0 * spec.strike_step)) ** 2) / (2.0 * (120.0**2)))
                call_wall = np.exp(-((k_grid - (atm_center + 4.0 * spec.strike_step)) ** 2) / (2.0 * (120.0**2)))
            else:
                put_wall = np.exp(-((k_grid - (atm_center - 2.0 * spec.strike_step)) ** 2) / (2.0 * (30.0**2)))
                call_wall = np.exp(-((k_grid - (atm_center + 3.0 * spec.strike_step)) ** 2) / (2.0 * (30.0**2)))

            wall_boost = np.where(opt_grid == "P", 1.8 * put_wall, 2.0 * call_wall)
            expiry_oi_weight = {"NEAR": 0.75, "NEXT": 1.15, "FAR": 0.55}[bucket]
            oi_mean = spec.oi_scale * expiry_oi_weight * (0.45 * oi_decay + wall_boost)
            # Keep OI stable across bars for each (strike, option_type, expiry) with mild intraday drift
            base_oi = rng.poisson(np.maximum(oi_mean[: n_k * 2], 10.0))
            oi_tile = np.tile(base_oi, n_bars)
            oi_drift = np.repeat(np.arange(n_bars), n_k * 2) * rng.integers(0, 3, size=len(theo_px))
            open_interest = (oi_tile + oi_drift).astype(np.int64)

            chunk = pd.DataFrame(
                {
                    "timestamp": ts_col,
                    "symbol": spec.symbol,
                    "instrument_type": spec.instrument_type,
                    "expiry": expiry_ts,
                    "expiry_bucket": bucket,
                    "dte": np.round(dte_col, 6),
                    "strike": k_grid,
                    "option_type": opt_grid,
                    "forward_price": np.round(fwd_col, 4),
                    "risk_free_rate": np.full(len(theo_px), spec.risk_free_rate, dtype=np.float64),
                    "contract_multiplier": np.full(
                        len(theo_px), spec.contract_multiplier, dtype=np.float64
                    ),
                    "bid": bid,
                    "ask": ask,
                    "mid": mid,
                    "volume": volume,
                    "open_interest": open_interest,
                    "true_iv": np.round(true_iv, 6),
                    "data_source": SYNTHETIC_LABEL,
                }
            )
            chunks.append(chunk)

    df = pd.concat(chunks, ignore_index=True)
    df = df.sort_values(["timestamp", "symbol", "dte", "strike", "option_type"]).reset_index(
        drop=True
    )
    return df


class ParquetVault:
    """Cache-first, schema-validated ZSTD Apache Parquet storage layer."""

    def __init__(self, cache_dir: Path | str = Path("data/raw")) -> None:
        self.cache_dir = Path(cache_dir)

    def write_table(self, df: pd.DataFrame, path: Path | str) -> Path:
        """Validate schema and write DataFrame as ZSTD-compressed Apache Parquet."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)

        table = pa.Table.from_pandas(df, schema=PARQUET_SCHEMA, preserve_index=False)
        validate_parquet_schema(table)

        existing_meta = table.schema.metadata or {}
        custom_meta = {
            **existing_meta,
            b"dataset_origin": SYNTHETIC_LABEL.encode("utf-8"),
            b"schema_version": SCHEMA_VERSION.encode("utf-8"),
            b"disclaimer": (
                b"Synthetic options-on-futures and index chain for educational/portfolio demo only."
            ),
        }
        table = table.replace_schema_metadata(custom_meta)
        pq.write_table(table, target, compression="zstd", compression_level=3)
        return target

    def read_table(
        self,
        path: Path | str,
        columns: list[str] | None = None,
        filters: Any = None,
    ) -> pd.DataFrame:
        """Read Parquet file with optional column projection & predicate pushdown."""
        target = Path(path)
        file_schema = pq.read_schema(target)
        for field in PARQUET_SCHEMA:
            if field.name not in file_schema.names:
                raise ValueError(f"Cached Parquet file missing column '{field.name}'.")
            if not file_schema.field(field.name).type.equals(field.type):
                raise ValueError(
                    f"Cached Parquet column '{field.name}' has invalid type "
                    f"{file_schema.field(field.name).type}."
                )

        table = pq.read_table(target, columns=columns, filters=filters)
        validate_parquet_schema(table, required_columns=columns)
        return table.to_pandas()

    def load_or_generate(
        self,
        filename: str = "synthetic_options_chain.parquet",
        force_rebuild: bool = False,
        seed: int = 42,
        columns: list[str] | None = None,
        filters: Any = None,
    ) -> tuple[pd.DataFrame, bool]:
        """Load cached Parquet dataset or generate and cache it on first run.

        Returns ``(dataframe, cache_hit)``.
        """
        target = self.cache_dir / filename
        cache_hit = target.exists() and not force_rebuild
        if not cache_hit:
            df_full = generate_synthetic_options_chain(seed=seed)
            self.write_table(df_full, target)

        df = self.read_table(target, columns=columns, filters=filters)
        return df, cache_hit
