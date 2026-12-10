"""From raw quotes to a volatility surface, skew metrics and dealer gamma."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .blackscholes import black_price, greeks, implied_vol
from .sources import Chain


@dataclass
class Analysis:
    chain: Chain
    r: float
    quotes: pd.DataFrame          # every quote, with mid, T, F, smile IV and Greeks
    smile: pd.DataFrame           # OTM quotes used to build each expiry's smile
    expiries: pd.DataFrame        # one row per expiry: ATM IV, 25-delta skew, straddle...
    gex_by_strike: pd.DataFrame
    gex_profile: pd.DataFrame     # total dealer gamma vs hypothetical spot
    summary: dict = field(default_factory=dict)


# ------------------------------------------------------------------ forward
def implied_forwards(q: pd.DataFrame, spot: float, r: float) -> pd.Series:
    """Forward per expiry from put-call parity: F = K + (C - P) / D.

    Uses the three strikes where |C - P| is smallest (closest to the money,
    where both quotes are tightest) and takes the median.
    """
    out = {}
    for exp, g in q.groupby("expiry"):
        T, D = g["T"].iat[0], g["D"].iat[0]
        live = g[(g["bid"] > 0) & (g["ask"] > g["bid"])]
        pc = live.pivot_table(index="strike", columns="type", values="mid")
        if {"C", "P"} <= set(pc.columns):
            pc = pc.dropna()
            pc = pc.loc[(pc["C"] - pc["P"]).abs().nsmallest(3).index]
            out[exp] = float(np.median(pc.index + (pc["C"] - pc["P"]) / D))
        else:
            out[exp] = spot * np.exp(r * T)
    return pd.Series(out)


# ------------------------------------------------------------------- smile
def _interp(x, xp, fp):
    """np.interp that returns NaN outside the observed range instead of clamping."""
    order = np.argsort(xp)
    xp, fp = np.asarray(xp)[order], np.asarray(fp)[order]
    y = np.interp(x, xp, fp)
    return np.where((np.asarray(x) < xp[0]) | (np.asarray(x) > xp[-1]), np.nan, y)


def analyse(chain: Chain, r: float = 0.04, max_rel_spread: float = 0.6) -> Analysis:
    q = chain.quotes.copy()
    q["dte"] = q["expiry"].map(lambda e: (e - chain.asof).days)
    q = q[q["dte"] >= 1].copy()
    q["T"] = q["dte"] / 365.0
    q["D"] = np.exp(-r * q["T"])
    q["mid"] = (q["bid"] + q["ask"]) / 2
    q["is_call"] = q["type"] == "C"

    fwd = implied_forwards(q, chain.spot, r)
    q["F"] = q["expiry"].map(fwd)
    q["k"] = np.log(q["strike"] / q["F"])

    # Smile: out-of-the-money side only (puts below the forward, calls above).
    otm = np.where(q["is_call"], q["strike"] >= q["F"], q["strike"] < q["F"])
    rel_spread = (q["ask"] - q["bid"]) / q["mid"].where(q["mid"] > 0)
    good = otm & (q["bid"] > 0) & (q["mid"] >= 0.02) & (rel_spread <= max_rel_spread)
    s = q[good].copy()
    args = (s["F"].values, s["strike"].values, s["T"].values, s["D"].values, s["is_call"].values)
    s["iv"] = implied_vol(s["mid"].values, *args)
    s["iv_bid"] = implied_vol(s["bid"].values, *args)
    s["iv_ask"] = implied_vol(s["ask"].values, *args)
    s = s.dropna(subset=["iv"])
    s["fdelta"] = black_fwd_delta(s["F"], s["strike"], s["T"], s["iv"])
    s = s.sort_values(["expiry", "strike"]).reset_index(drop=True)

    # Every strike borrows the smile IV at that strike, so calls and puts share one vol.
    q["iv"] = np.nan
    for exp, g in s.groupby("expiry"):
        m = q["expiry"] == exp
        q.loc[m, "iv"] = _interp(q.loc[m, "k"].values, g["k"].values, g["iv"].values)
    priced = q.dropna(subset=["iv"]).copy()
    gk = greeks(chain.spot, priced["F"].values, priced["strike"].values, priced["T"].values,
                priced["iv"].values, priced["D"].values, priced["is_call"].values, r)
    for name, vals in gk.items():
        priced[name] = vals

    expiries = _expiry_table(s, chain.spot)
    gex_by_strike, gex_profile = _gamma_exposure(priced, chain.spot, r)
    a = Analysis(chain, r, priced, s, expiries, gex_by_strike, gex_profile)
    a.summary = _summary(a)
    return a


def black_fwd_delta(F, K, T, iv):
    """Forward (undiscounted) call delta N(d1); a put's is N(d1) - 1."""
    from scipy.special import ndtr
    v = iv * np.sqrt(T)
    return ndtr((np.log(F / K) + 0.5 * v * v) / v)


def _expiry_table(s: pd.DataFrame, spot: float) -> pd.DataFrame:
    rows = []
    for exp, g in s.groupby("expiry"):
        T, F, D = g["T"].iat[0], g["F"].iat[0], g["D"].iat[0]
        atm = float(_interp([0.0], g["k"], g["iv"])[0])
        # Call delta falls as strike rises, so interpolate IV against N(d1).
        c25 = float(_interp([0.25], g["fdelta"], g["iv"])[0])
        p25 = float(_interp([0.75], g["fdelta"], g["iv"])[0])   # put delta -0.25
        straddle = float(black_price(F, F, T, atm, D, True) * 2) if np.isfinite(atm) else np.nan
        rows.append({
            "expiry": exp, "dte": int(g["dte"].iat[0]), "T": T, "forward": F,
            "atm_iv": atm, "put25_iv": p25, "call25_iv": c25,
            "rr25": c25 - p25, "bf25": 0.5 * (c25 + p25) - atm,
            "straddle": straddle, "move_pct": straddle / spot,
            "points": len(g), "k_min": g["k"].min(), "k_max": g["k"].max(),
        })
    return pd.DataFrame(rows)


def constant_maturity(expiries: pd.DataFrame, days: float, col: str = "atm_iv") -> float:
    """Interpolate a metric to a fixed tenor. ATM vol is interpolated in total variance."""
    e = expiries.dropna(subset=[col]).sort_values("dte")
    if e.empty or days < e["dte"].min() or days > e["dte"].max():
        return float("nan")
    t = days / 365.0
    if col == "atm_iv":
        w = np.interp(t, e["T"], e[col] ** 2 * e["T"])
        return float(np.sqrt(w / t))
    return float(np.interp(days, e["dte"], e[col]))


# -------------------------------------------------------------------- gamma
def _gamma_exposure(p: pd.DataFrame, spot: float, r: float):
    """Dealer gamma in $ per 1% move, under the common convention that dealers
    are long the calls and short the puts that customers hold.
    """
    sign = np.where(p["is_call"], 1.0, -1.0)
    p = p.assign(gex=sign * p["gamma"] * p["oi"] * 100 * spot * spot * 0.01)
    by_strike = (p.groupby("strike")
                 .agg(gex=("gex", "sum"),
                      call_oi=("oi", lambda x: x[p.loc[x.index, "is_call"]].sum()),
                      put_oi=("oi", lambda x: x[~p.loc[x.index, "is_call"]].sum()))
                 .reset_index())

    # Re-price gamma at hypothetical spots, holding each strike's IV fixed (sticky strike).
    levels = spot * np.linspace(0.85, 1.15, 121)
    F = p["F"].values[None, :] * (levels[:, None] / spot)
    g = greeks(levels[:, None], F, p["strike"].values[None, :], p["T"].values[None, :],
               p["iv"].values[None, :], p["D"].values[None, :], p["is_call"].values[None, :], r)["gamma"]
    total = (g * (sign * p["oi"].values)[None, :] * 100 * levels[:, None] ** 2 * 0.01).sum(axis=1)
    profile = pd.DataFrame({"spot": levels, "gex": total})
    return by_strike, profile


def gamma_flip(profile: pd.DataFrame, spot: float) -> float:
    """Spot level nearest today's where total dealer gamma changes sign."""
    x, y = profile["spot"].values, profile["gex"].values
    idx = np.where(np.sign(y[:-1]) != np.sign(y[1:]))[0]
    if idx.size == 0:
        return float("nan")
    flips = x[idx] - y[idx] * (x[idx + 1] - x[idx]) / (y[idx + 1] - y[idx])
    return float(flips[np.argmin(np.abs(flips - spot))])


# ------------------------------------------------------------------ summary
def _summary(a: Analysis) -> dict:
    e, spot = a.expiries, a.chain.spot
    q = a.chain.quotes
    atm30, atm90 = constant_maturity(e, 30), constant_maturity(e, 90)
    rr30 = constant_maturity(e, 30, "rr25")
    bf30 = constant_maturity(e, 30, "bf25")
    net_gex = float(a.gex_by_strike["gex"].sum())
    flip = gamma_flip(a.gex_profile, spot)
    puts, calls = q[q["type"] == "P"], q[q["type"] == "C"]
    return {
        "atm30": atm30, "atm90": atm90, "slope": atm90 - atm30,
        "rr30": rr30, "bf30": bf30, "net_gex": net_gex, "flip": flip,
        "pc_oi": float(puts["oi"].sum() / max(calls["oi"].sum(), 1)),
        "pc_vol": float(puts["volume"].sum() / max(calls["volume"].sum(), 1)),
        "move30": constant_maturity(e, 30, "move_pct"),
    }


def headline(a: Analysis) -> str:
    """One-sentence finding for the page title."""
    s, t = a.summary, a.chain.ticker
    shape = ("in contango" if s["slope"] > 0.002 else
             "inverted" if s["slope"] < -0.002 else "flat")
    rich, cheap = ("puts", "calls") if s["rr30"] < 0 else ("calls", "puts")
    return (f"{t} 30-day vol is {s['atm30'] * 100:.1f}%, 25Δ {rich} trade "
            f"{abs(s['rr30']) * 100:.1f} vols over {cheap}, and the curve is {shape}")


def surface_grid(a: Analysis, lo: float = 0.10, hi: float = 0.90, step: float = 0.02):
    """IV on a call-delta grid, one row per expiry; NaN where the smile has no quotes.

    A delta grid lines every expiry up on the same risk-based scale, so short
    and long tenors cover comparable ranges (a strike grid would not).
    """
    d = np.round(np.arange(lo, hi + 1e-9, step), 4)
    z = [_interp(d, g["fdelta"].values, g["iv"].values) for _, g in a.smile.groupby("expiry")]
    return d, np.array(z)
