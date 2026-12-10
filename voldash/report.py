"""Render an Analysis into one HTML page.

By default the page loads Plotly.js and the Schibsted Grotesk font from public
CDNs. With ``offline=True`` both are embedded, so the file opens with no network.
"""
from __future__ import annotations

import base64
import json
import math
import re
from pathlib import Path

import numpy as np

from .analytics import Analysis, headline, surface_grid

TEMPLATE = Path(__file__).with_name("template.html")
FONT = Path(__file__).with_name("fonts") / "SchibstedGrotesk-latin.woff2"

PLOTLY_VERSION = "2.35.2"
PLOTLY_CDN = f'<script src="https://cdn.plot.ly/plotly-{PLOTLY_VERSION}.min.js"></script>'
FONTS_CDN = ('<link rel="preconnect" href="https://fonts.googleapis.com">\n'
             '<link href="https://fonts.googleapis.com/css2?family=Schibsted+Grotesk:'
             'wght@400;500;700;800&display=swap" rel="stylesheet">')


class OfflineError(RuntimeError):
    """Plotly.js could not be found for an offline build."""


def plotly_js(path: str | Path | None = None) -> str:
    """The Plotly.js source to embed.

    Uses ``path`` if given, otherwise the copy bundled with the ``plotly`` Python
    package (plotly 5.24.x ships Plotly.js 2.35.2, the version the page is written for).
    """
    if path is None:
        try:
            from plotly.offline import get_plotlyjs
        except ImportError:
            raise OfflineError(
                "offline mode needs Plotly.js: pip install 'plotly==5.24.1', "
                f"or pass --plotly-js pointing at plotly-{PLOTLY_VERSION}.min.js") from None
        js = get_plotlyjs()
    else:
        js = Path(path).read_text(encoding="utf-8")
    m = re.search(r"plotly\.js v(\d+\.\d+\.\d+)", js[:500])
    if not m:
        raise OfflineError(f"{path or 'plotly package'} does not look like plotly.min.js")
    if m.group(1).split(".")[0] != PLOTLY_VERSION.split(".")[0]:
        raise OfflineError(
            f"found Plotly.js {m.group(1)}, but the page is written for {PLOTLY_VERSION}; "
            "install plotly==5.24.1 or pass --plotly-js with a 2.x build")
    if "</script" in js.lower():  # would end the inline <script> early
        js = re.sub(r"</(script)", r"<\\/\1", js, flags=re.I)
    return js


def _font_face() -> str:
    b64 = base64.b64encode(FONT.read_bytes()).decode("ascii")
    return ("<style>@font-face{font-family:'Schibsted Grotesk';font-style:normal;"
            "font-weight:400 800;font-display:swap;"
            f"src:url(data:font/woff2;base64,{b64}) format('woff2')}}</style>")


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


def render(a: Analysis, out: str | Path, offline: bool = False,
           plotly_path: str | Path | None = None) -> Path:
    """Write the dashboard. ``offline`` embeds Plotly.js and the font (about 4.6 MB)."""
    data = json.dumps(payload(a), separators=(",", ":")).replace("<", "\\u003c")
    if offline:
        fonts = _font_face()
        plotly = f"<script>{plotly_js(plotly_path)}</script>"
    else:
        fonts, plotly = FONTS_CDN, PLOTLY_CDN
    html = TEMPLATE.read_text(encoding="utf-8")
    html = html.replace("__TITLE__", f"{a.chain.ticker} volatility dashboard")
    html = html.replace("<!--__FONTS__-->", fonts, 1).replace("/*__DATA__*/", data, 1)
    html = html.replace("<!--__PLOTLY__-->", plotly, 1)  # last: nothing is scanned after it
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    return out
