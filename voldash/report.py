"""Render an Analysis into one self-contained HTML page."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from .analytics import Analysis, headline, surface_grid

TEMPLATE = Path(__file__).with_name("template.html")


def _clean(x):
    """JSON-safe: NaN/inf -> None, numpy -> python, rounded to keep the page small."""
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [_clean(v) for v in x]
    if isinstance(x, (float, np.floating)):
        x = float(x)
        return None if not math.isfinite(x) else round(x, 6)
    if isinstance(x, np.integer):
        return int(x)
    if hasattr(x, "isoformat"):
        return x.isoformat()
    return x


def payload(a: Analysis) -> dict:
    c, spot = a.chain, a.chain.spot
    smiles = []
    for exp, g in a.smile.groupby("expiry"):
        smiles.append({
            "expiry": exp, "dte": int(g["dte"].iat[0]),
            "strike": g["strike"].values, "kf": (g["strike"] / g["F"]).values,
            "delta": g["fdelta"].values, "iv": g["iv"].values,
            "ivb": g["iv_bid"].values, "iva": g["iv_ask"].values,
            "type": g["type"].tolist(),
        })
    d, z = surface_grid(a)
    near = a.gex_by_strike[(a.gex_by_strike["strike"] - spot).abs() <= 0.12 * spot]
    cols = ["expiry", "dte", "forward", "atm_iv", "put25_iv", "call25_iv",
            "rr25", "bf25", "straddle", "move_pct"]
    return _clean({
        "meta": {"ticker": c.ticker, "spot": spot, "asof": c.asof, "source": c.source,
                 "simulated": c.simulated, "r": a.r, "headline": headline(a),
                 "quotes": int(len(c.quotes)), "used": int(len(a.smile))},
        "summary": a.summary,
        "expiries": a.expiries[cols].to_dict("records"),
        "smiles": smiles,
        "surface": {"d": d, "dte": a.expiries["dte"].values, "z": z},
        "gex": {"strike": near["strike"].values, "gex": near["gex"].values,
                "call_oi": near["call_oi"].values, "put_oi": near["put_oi"].values},
        "profile": {"spot": a.gex_profile["spot"].values, "gex": a.gex_profile["gex"].values},
    })


def render(a: Analysis, out: str | Path) -> Path:
    data = json.dumps(payload(a), separators=(",", ":")).replace("<", "\\u003c")
    html = TEMPLATE.read_text().replace("/*__DATA__*/", data)
    html = html.replace("__TITLE__", f"{a.chain.ticker} volatility dashboard")
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html)
    return out
