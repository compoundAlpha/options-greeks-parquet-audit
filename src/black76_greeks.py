"""Vectorized Black-76 option pricer, hybrid IV solver, Greeks, GEX, and skew analytics."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import ndtr

_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)


def _norm_pdf(x: np.ndarray) -> np.ndarray:
    """Standard normal probability density function."""
    return _INV_SQRT_2PI * np.exp(-0.5 * x * x)


def _normalize_option_type(option_type: Any) -> np.ndarray:
    """Normalize option types ('C'/'CALL', 'P'/'PUT', or bool) into boolean is_call array."""
    arr = np.asarray(option_type)
    if arr.dtype == np.bool_:
        return arr
    upper = np.char.upper(arr.astype(str))
    is_call = (upper == "C") | (upper == "CALL")
    is_put = (upper == "P") | (upper == "PUT")
    if not np.all(is_call | is_put):
        invalid = np.unique(arr[~(is_call | is_put)])
        raise ValueError(f"Unsupported option_type values: {invalid.tolist()}")
    return is_call


def _broadcast_inputs(
    forward: Any,
    strike: Any,
    time_to_expiry: Any,
    rate: Any,
    sigma: Any,
    option_type: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Broadcast pricing inputs to a common shape."""
    is_call = _normalize_option_type(option_type)
    f, k, t, r, s, c = np.broadcast_arrays(
        np.asarray(forward, dtype=np.float64),
        np.asarray(strike, dtype=np.float64),
        np.asarray(time_to_expiry, dtype=np.float64),
        np.asarray(rate, dtype=np.float64),
        np.asarray(sigma, dtype=np.float64),
        np.asarray(is_call, dtype=bool),
    )
    return f, k, t, r, s, c


def black76_price(
    forward: Any,
    strike: Any,
    time_to_expiry: Any,
    rate: Any,
    sigma: Any,
    option_type: Any,
) -> np.ndarray:
    """Compute vectorized Black-76 option prices for futures/forward underlyings."""
    f, k, t, r, s, is_call = _broadcast_inputs(
        forward, strike, time_to_expiry, rate, sigma, option_type
    )
    shape = f.shape
    f_1d = f.ravel()
    k_1d = k.ravel()
    t_1d = t.ravel()
    r_1d = r.ravel()
    s_1d = s.ravel()
    c_1d = is_call.ravel()

    disc = np.where(t_1d > 0.0, np.exp(-r_1d * t_1d), 1.0)
    intrinsic = disc * np.where(c_1d, np.maximum(f_1d - k_1d, 0.0), np.maximum(k_1d - f_1d, 0.0))

    active = (t_1d > 0.0) & (s_1d > 0.0) & (f_1d > 0.0) & (k_1d > 0.0)
    prices = intrinsic.copy()

    if np.any(active):
        fa = f_1d[active]
        ka = k_1d[active]
        ta = t_1d[active]
        sa = s_1d[active]
        da = disc[active]
        ca = c_1d[active]

        vol_sqrt_t = sa * np.sqrt(ta)
        d1 = (np.log(fa / ka) + 0.5 * sa * sa * ta) / vol_sqrt_t
        d2 = d1 - vol_sqrt_t

        call_px = da * (fa * ndtr(d1) - ka * ndtr(d2))
        put_px = da * (ka * ndtr(-d2) - fa * ndtr(-d1))
        prices[active] = np.where(ca, call_px, put_px)

    return prices.reshape(shape)


def black76_greeks(
    forward: Any,
    strike: Any,
    time_to_expiry: Any,
    rate: Any,
    sigma: Any,
    option_type: Any,
) -> dict[str, np.ndarray]:
    """Compute vectorized Black-76 price and first/second-order Greeks.

    Returns a dictionary containing:
        - price: discounted Black-76 option value
        - delta: dV / dF
        - gamma: d2V / dF2
        - vega: dV / dsigma (per 1.00 vol change)
        - vega_1pct: dV / dsigma per 1% (0.01) vol change
        - theta: -dV / dT (annualized time decay)
        - theta_daily: theta / 365.0
    """
    f, k, t, r, s, is_call = _broadcast_inputs(
        forward, strike, time_to_expiry, rate, sigma, option_type
    )
    shape = f.shape
    n = f.size

    f_1d = f.ravel()
    k_1d = k.ravel()
    t_1d = t.ravel()
    r_1d = r.ravel()
    s_1d = s.ravel()
    c_1d = is_call.ravel()

    disc = np.where(t_1d > 0.0, np.exp(-r_1d * t_1d), 1.0)
    price = disc * np.where(c_1d, np.maximum(f_1d - k_1d, 0.0), np.maximum(k_1d - f_1d, 0.0))

    delta = np.where(
        c_1d,
        np.where(f_1d > k_1d, disc, 0.0),
        np.where(k_1d > f_1d, -disc, 0.0),
    )
    gamma = np.zeros(n, dtype=np.float64)
    vega = np.zeros(n, dtype=np.float64)
    theta = np.zeros(n, dtype=np.float64)

    active = (t_1d > 0.0) & (s_1d > 0.0) & (f_1d > 0.0) & (k_1d > 0.0)
    if np.any(active):
        fa = f_1d[active]
        ka = k_1d[active]
        ta = t_1d[active]
        ra = r_1d[active]
        sa = s_1d[active]
        da = disc[active]
        ca = c_1d[active]

        sqrt_t = np.sqrt(ta)
        vol_sqrt_t = sa * sqrt_t
        d1 = (np.log(fa / ka) + 0.5 * sa * sa * ta) / vol_sqrt_t
        d2 = d1 - vol_sqrt_t
        pdf_d1 = _norm_pdf(d1)

        call_px = da * (fa * ndtr(d1) - ka * ndtr(d2))
        put_px = da * (ka * ndtr(-d2) - fa * ndtr(-d1))
        px_a = np.where(ca, call_px, put_px)

        price[active] = px_a
        delta[active] = np.where(ca, da * ndtr(d1), -da * ndtr(-d1))
        gamma[active] = (da * pdf_d1) / (fa * vol_sqrt_t)
        vega[active] = da * fa * pdf_d1 * sqrt_t
        theta[active] = -(da * fa * pdf_d1 * sa) / (2.0 * sqrt_t) + ra * px_a

    return {
        "price": price.reshape(shape),
        "delta": delta.reshape(shape),
        "gamma": gamma.reshape(shape),
        "vega": vega.reshape(shape),
        "vega_1pct": (vega * 0.01).reshape(shape),
        "theta": theta.reshape(shape),
        "theta_daily": (theta / 365.0).reshape(shape),
    }


def implied_volatility_black76(
    market_price: Any,
    forward: Any,
    strike: Any,
    time_to_expiry: Any,
    rate: Any,
    option_type: Any,
    tol: float = 1e-9,
    max_iter: int = 15,
    sigma_bounds: tuple[float, float] = (1e-6, 5.0),
) -> np.ndarray:
    """Solve Black-76 implied volatility via vectorized Newton-Raphson with Brent fallback.

    Returns ``np.nan`` for expired options or quotes violating no-arbitrage bounds.
    """
    is_call = _normalize_option_type(option_type)
    px, f, k, t, r, c = np.broadcast_arrays(
        np.asarray(market_price, dtype=np.float64),
        np.asarray(forward, dtype=np.float64),
        np.asarray(strike, dtype=np.float64),
        np.asarray(time_to_expiry, dtype=np.float64),
        np.asarray(rate, dtype=np.float64),
        np.asarray(is_call, dtype=bool),
    )
    shape = px.shape
    px_1d = px.ravel()
    f_1d = f.ravel()
    k_1d = k.ravel()
    t_1d = t.ravel()
    r_1d = r.ravel()
    c_1d = c.ravel()

    lo_sig, hi_sig = sigma_bounds
    iv = np.full(px_1d.shape, np.nan, dtype=np.float64)

    disc = np.where(t_1d > 0.0, np.exp(-r_1d * t_1d), 1.0)
    intrinsic = disc * np.where(c_1d, np.maximum(f_1d - k_1d, 0.0), np.maximum(k_1d - f_1d, 0.0))
    upper = disc * np.where(c_1d, f_1d, k_1d)

    valid = (
        np.isfinite(px_1d)
        & np.isfinite(f_1d)
        & np.isfinite(k_1d)
        & np.isfinite(t_1d)
        & np.isfinite(r_1d)
        & (t_1d > 0.0)
        & (f_1d > 0.0)
        & (k_1d > 0.0)
        & (px_1d > intrinsic + 1e-12)
        & (px_1d < upper - 1e-12)
    )

    if not np.any(valid):
        return iv.reshape(shape)

    idx = np.flatnonzero(valid)
    px_v = px_1d[idx]
    f_v = f_1d[idx]
    k_v = k_1d[idx]
    t_v = t_1d[idx]
    r_v = r_1d[idx]
    c_v = c_1d[idx]
    d_v = disc[idx]
    intr_v = intrinsic[idx]

    # Brenner-Subrahmanyam style initial guess using time value
    time_val = np.maximum(px_v - intr_v, 1e-8)
    sigma = np.sqrt(2.0 * math.pi / t_v) * (time_val / (d_v * 0.5 * (f_v + k_v)))
    sigma = np.clip(sigma, 0.05, 2.0)

    sqrt_t_v = np.sqrt(t_v)
    log_fk = np.log(f_v / k_v)

    for _ in range(max_iter):
        vol_sqrt_t = sigma * sqrt_t_v
        d1 = (log_fk + 0.5 * sigma * sigma * t_v) / vol_sqrt_t
        d2 = d1 - vol_sqrt_t

        model_px = d_v * np.where(
            c_v,
            f_v * ndtr(d1) - k_v * ndtr(d2),
            k_v * ndtr(-d2) - f_v * ndtr(-d1),
        )
        diff = model_px - px_v
        if np.all(np.abs(diff) <= tol):
            break

        vega = d_v * f_v * _norm_pdf(d1) * sqrt_t_v
        safe = vega > 1e-10
        step = np.where(safe, diff / np.where(safe, vega, 1.0), 0.0)
        # Dampen large steps to maintain stability near wings
        step = np.clip(step, -0.5, 0.5)
        sigma = np.where(safe & (np.abs(diff) > tol), np.clip(sigma - step, lo_sig, hi_sig), sigma)

    final_px = black76_price(f_v, k_v, t_v, r_v, sigma, c_v)
    unconverged = np.abs(final_px - px_v) > tol

    if np.any(unconverged):
        for j in np.flatnonzero(unconverged):
            fj = float(f_v[j])
            kj = float(k_v[j])
            tj = float(t_v[j])
            rj = float(r_v[j])
            cj = bool(c_v[j])
            target = float(px_v[j])

            def _obj(sig: float) -> float:
                return float(black76_price(fj, kj, tj, rj, sig, cj)) - target

            try:
                f_lo = _obj(lo_sig)
                f_hi = _obj(hi_sig)
                if f_lo * f_hi <= 0.0:
                    sigma[j] = brentq(_obj, lo_sig, hi_sig, xtol=tol, maxiter=100)
                else:
                    sigma[j] = np.nan
            except ValueError:
                sigma[j] = np.nan

    iv[idx] = sigma
    return iv.reshape(shape)


def compute_gex_profile(chain_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute per-strike Net Gamma Exposure (GEX) and OI walls for a chain snapshot.

    Uses the standard dealer-positioning proxy:
        - Call GEX = +gamma * open_interest * multiplier * forward^2 * 0.01
        - Put GEX  = -gamma * open_interest * multiplier * forward^2 * 0.01

    Returns ``(strike_profile_df, summary_dict)``.
    """
    required = {
        "strike",
        "option_type",
        "gamma",
        "open_interest",
        "forward_price",
        "contract_multiplier",
    }
    missing = required - set(chain_df.columns)
    if missing:
        raise ValueError(f"Missing required columns for GEX calculation: {sorted(missing)}")
    if chain_df.empty:
        raise ValueError("Cannot compute GEX profile from an empty DataFrame.")

    df = chain_df.copy()
    is_call = _normalize_option_type(df["option_type"].to_numpy())
    sign = np.where(is_call, 1.0, -1.0)

    gamma_vals = df["gamma"].fillna(0.0).to_numpy(dtype=np.float64)
    oi_vals = df["open_interest"].fillna(0.0).to_numpy(dtype=np.float64)
    fwd_vals = df["forward_price"].to_numpy(dtype=np.float64)
    mult_vals = df["contract_multiplier"].to_numpy(dtype=np.float64)

    gex_vals = sign * gamma_vals * oi_vals * mult_vals * (fwd_vals**2) * 0.01
    df["_call_oi"] = np.where(is_call, oi_vals, 0.0)
    df["_put_oi"] = np.where(~is_call, oi_vals, 0.0)
    df["_call_gex"] = np.where(is_call, gex_vals, 0.0)
    df["_put_gex"] = np.where(~is_call, gex_vals, 0.0)

    profile = (
        df.groupby("strike", as_index=False)
        .agg(
            call_oi=("_call_oi", "sum"),
            put_oi=("_put_oi", "sum"),
            call_gex=("_call_gex", "sum"),
            put_gex=("_put_gex", "sum"),
        )
        .sort_values("strike")
        .reset_index(drop=True)
    )
    profile["net_gex"] = profile["call_gex"] + profile["put_gex"]

    forward_ref = float(np.median(fwd_vals))
    call_wall_row = profile.loc[profile["call_oi"].idxmax()]
    put_wall_row = profile.loc[profile["put_oi"].idxmax()]
    total_net_gex = float(profile["net_gex"].sum())

    # Estimate zero-gamma strike via linear interpolation between adjacent sign flips
    zero_gamma_level = float("nan")
    strikes = profile["strike"].to_numpy(dtype=np.float64)
    net_gex = profile["net_gex"].to_numpy(dtype=np.float64)
    crossings: list[float] = []
    for i in range(len(strikes) - 1):
        g0, g1 = net_gex[i], net_gex[i + 1]
        if g0 == 0.0:
            crossings.append(float(strikes[i]))
        elif (g0 < 0.0 < g1) or (g0 > 0.0 > g1):
            frac = abs(g0) / (abs(g0) + abs(g1))
            crossings.append(float(strikes[i] + frac * (strikes[i + 1] - strikes[i])))
    if crossings:
        zero_gamma_level = min(crossings, key=lambda x: abs(x - forward_ref))

    summary = {
        "forward_price": forward_ref,
        "call_wall_strike": float(call_wall_row["strike"]),
        "call_wall_oi": float(call_wall_row["call_oi"]),
        "put_wall_strike": float(put_wall_row["strike"]),
        "put_wall_oi": float(put_wall_row["put_oi"]),
        "total_net_gex": total_net_gex,
        "zero_gamma_level": zero_gamma_level,
        "gex_regime": "POSITIVE_GAMMA" if total_net_gex >= 0.0 else "NEGATIVE_GAMMA",
    }
    return profile, summary


def _interp_at_target(x_vals: np.ndarray, y_vals: np.ndarray, target: float) -> float:
    """Linearly interpolate y(target) only if target lies inside [min(x), max(x)]."""
    mask = np.isfinite(x_vals) & np.isfinite(y_vals)
    if np.sum(mask) < 2:
        return float("nan")
    xv = x_vals[mask]
    yv = y_vals[mask]
    order = np.argsort(xv)
    xv = xv[order]
    yv = yv[order]
    if target < xv[0] or target > xv[-1]:
        return float("nan")
    return float(np.interp(target, xv, yv))


def compute_25d_skew(expiry_df: pd.DataFrame) -> dict[str, float]:
    """Compute 25-delta IV skew (25D Put IV - 25D Call IV) and butterfly for one expiry."""
    required = {"strike", "option_type", "delta", "iv", "forward_price"}
    missing = required - set(expiry_df.columns)
    if missing:
        raise ValueError(f"Missing required columns for 25D skew: {sorted(missing)}")

    if expiry_df.empty:
        return {
            "iv_atm": float("nan"),
            "iv_25d_put": float("nan"),
            "iv_25d_call": float("nan"),
            "skew_25d": float("nan"),
            "skew_25d_vp": float("nan"),
            "butterfly_25d": float("nan"),
            "butterfly_25d_vp": float("nan"),
        }

    is_call = _normalize_option_type(expiry_df["option_type"].to_numpy())
    calls = expiry_df.loc[is_call]
    puts = expiry_df.loc[~is_call]
    forward_ref = float(np.median(expiry_df["forward_price"].to_numpy(dtype=np.float64)))

    iv_25d_put = _interp_at_target(
        puts["delta"].to_numpy(dtype=np.float64),
        puts["iv"].to_numpy(dtype=np.float64),
        -0.25,
    )
    iv_25d_call = _interp_at_target(
        calls["delta"].to_numpy(dtype=np.float64),
        calls["iv"].to_numpy(dtype=np.float64),
        0.25,
    )

    atm_candidates = []
    for side in (calls, puts):
        if not side.empty:
            val = _interp_at_target(
                side["strike"].to_numpy(dtype=np.float64),
                side["iv"].to_numpy(dtype=np.float64),
                forward_ref,
            )
            if math.isfinite(val):
                atm_candidates.append(val)
    iv_atm = float(np.mean(atm_candidates)) if atm_candidates else float("nan")

    skew_25d = iv_25d_put - iv_25d_call
    butterfly_25d = 0.5 * (iv_25d_put + iv_25d_call) - iv_atm

    return {
        "iv_atm": iv_atm,
        "iv_25d_put": iv_25d_put,
        "iv_25d_call": iv_25d_call,
        "skew_25d": skew_25d,
        "skew_25d_vp": skew_25d * 100.0 if math.isfinite(skew_25d) else float("nan"),
        "butterfly_25d": butterfly_25d,
        "butterfly_25d_vp": (
            butterfly_25d * 100.0 if math.isfinite(butterfly_25d) else float("nan")
        ),
    }
