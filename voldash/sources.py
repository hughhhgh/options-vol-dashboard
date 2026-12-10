"""Option-chain loaders. Each returns a Chain with one normalised DataFrame.

Columns: expiry (datetime.date), strike, type ('C' or 'P'), bid, ask,
volume, oi.
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .blackscholes import black_price

COLUMNS = ["expiry", "strike", "type", "bid", "ask", "volume", "oi"]


@dataclass
class Chain:
    ticker: str
    spot: float
    asof: dt.date
    source: str
    quotes: pd.DataFrame
    simulated: bool = False


def _pick_expiries(expiries: list[dt.date], asof: dt.date, max_n: int) -> list[dt.date]:
    """Keep up to max_n expiries out to ~13 months, spaced roughly evenly in log(DTE)."""
    exps = sorted(e for e in expiries if 1 <= (e - asof).days <= 400)
    if len(exps) <= max_n:
        return exps
    dte = np.array([(e - asof).days for e in exps], float)
    targets = np.geomspace(dte.min(), dte.max(), max_n)
    # Greedy: each target takes the nearest expiry not already taken, so two
    # targets that land on the same date don't silently cost an expiry.
    free = np.ones(len(exps), bool)
    for t in targets:
        dist = np.where(free, np.abs(np.log(dte / t)), np.inf)
        free[int(np.argmin(dist))] = False
    return [e for e, f in zip(exps, free) if not f]


# --------------------------------------------------------------------- live
def from_yfinance(ticker: str, max_expiries: int = 12) -> Chain:
    """Delayed chain from Yahoo Finance via yfinance (run this on your own machine)."""
    import yfinance as yf

    tk = yf.Ticker(ticker)
    asof = dt.date.today()
    try:
        spot = float(tk.fast_info["last_price"])
    except Exception:
        spot = float(tk.history(period="5d")["Close"].iloc[-1])

    expiries = [dt.date.fromisoformat(e) for e in tk.options]
    frames = []
    for exp in _pick_expiries(expiries, asof, max_expiries):
        oc = tk.option_chain(exp.isoformat())
        for raw, typ in ((oc.calls, "C"), (oc.puts, "P")):
            frames.append(pd.DataFrame({
                "expiry": exp,
                "strike": raw["strike"].astype(float),
                "type": typ,
                "bid": raw["bid"].astype(float),
                "ask": raw["ask"].astype(float),
                "volume": raw["volume"].fillna(0).astype(float),
                "oi": raw["openInterest"].fillna(0).astype(float),
            }))
    quotes = pd.concat(frames, ignore_index=True)
    return Chain(ticker.upper(), spot, asof, "Yahoo Finance (delayed)", quotes)


def from_csv(path: str, ticker: str, spot: float, asof: dt.date | None = None) -> Chain:
    """A chain you saved earlier (see build.py --save-csv) or exported elsewhere."""
    quotes = pd.read_csv(path)
    missing = set(COLUMNS) - set(quotes.columns)
    if missing:
        raise ValueError(f"CSV is missing columns: {sorted(missing)}")
    quotes["expiry"] = pd.to_datetime(quotes["expiry"]).dt.date
    return Chain(ticker.upper(), spot, asof or dt.date.today(), f"CSV: {path}", quotes[COLUMNS])


# ---------------------------------------------------------------- simulated
def simulated(asof: dt.date | None = None, spot: float = 600.0, r: float = 0.04,
              q: float = 0.013, seed: int = 7) -> Chain:
    """A synthetic index-like chain with realistic skew, term structure, spreads and OI.

    Used for the demo and tests. Prices come from a known vol surface plus
    quote noise, so the pipeline has to recover the surface from bid/ask.
    """
    asof = asof or dt.date.today()
    rng = np.random.default_rng(seed)

    expiries = []
    for days in (3, 7, 14, 21, 30, 45, 60, 90, 120, 180, 270, 365):
        d = asof + dt.timedelta(days=days)
        d += dt.timedelta(days=(4 - d.weekday()) % 7)      # roll to Friday
        while d in expiries:                                # e.g. 3d and 7d share a Friday
            d += dt.timedelta(days=7)
        expiries.append(d)

    rows = []
    for exp in expiries:
        T = (exp - asof).days / 365.0
        F = spot * np.exp((r - q) * T)
        D = np.exp(-r * T)
        atm = 0.17 - 0.04 * np.exp(-T / 0.25)               # upward-sloping term structure
        width = atm * np.sqrt(T)
        lo, hi = spot * np.exp(-4.5 * width), spot * np.exp(2.8 * width)
        step = 1.0 if T < 0.1 else 5.0
        strikes = np.arange(np.floor(max(lo, 0.5 * spot) / step) * step,
                            min(hi, 1.4 * spot), step)

        k = np.log(strikes / F)
        skew, curv = -0.20 / np.sqrt(T), 0.5 / np.sqrt(T)
        iv = np.maximum(atm + skew * k + curv * k * k, 0.6 * atm)

        for typ in ("C", "P"):
            is_call = typ == "C"
            fair = black_price(F, strikes, T, iv, D, is_call)
            mid = fair * (1 + rng.normal(0, 0.004, fair.size))
            spread = np.maximum(0.01, np.round(0.006 * mid + 0.01 + 0.02 * np.sqrt(mid) * (T < 0.05), 2))
            bid = np.maximum(np.round(mid - spread / 2, 2), 0.0)
            ask = np.round(mid + spread / 2, 2)

            z = k / (width + 0.01)
            side = np.where((k < 0) == (typ == "P"), 1.6 if typ == "P" else 1.2, 0.5)
            roundness = np.where(strikes % 25 == 0, 2.2, np.where(strikes % 5 == 0, 1.4, 1.0))
            oi = (30000 * np.exp(-0.5 * (z / 1.2) ** 2) * side * roundness
                  * np.exp(-T / 0.6) * rng.lognormal(0, 0.35, strikes.size))
            vol = oi * rng.uniform(0.05, 0.3, strikes.size) * (1.8 if T < 0.06 else 1.0)

            keep = fair >= 0.01
            rows.append(pd.DataFrame({
                "expiry": exp, "strike": strikes[keep], "type": typ,
                "bid": bid[keep], "ask": ask[keep],
                "volume": np.round(vol[keep]), "oi": np.round(oi[keep]),
            }))

    return Chain("DEMO", spot, asof, "Simulated chain (index-like parameters)",
                 pd.concat(rows, ignore_index=True), simulated=True)
