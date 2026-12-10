# Options volatility dashboard

Turns a raw option chain (bid/ask quotes) into a one-page volatility monitor:

- **IV smile** for every expiry, with a bid-IV-to-ask-IV band, on a strike, K/F or delta axis
- **ATM term structure** with the expected move implied by the ATM straddle
- **Skew by tenor**: 25Δ risk reversal and 25Δ butterfly
- **Volatility surface** in 3D on a delta grid
- **Dealer gamma exposure** by strike, the gamma profile across spot levels, and the gamma flip level
- **Open interest** by strike, plus an expiry summary table

The output is a single HTML file. By default it loads Plotly.js and the Schibsted Grotesk
font from public CDNs, so it needs a network connection to draw the charts. Build with
`--offline` to embed both and get a file that opens anywhere with no network (see below).

## Quick start

```bash
pip install -r requirements.txt

python build.py                        # simulated demo chain, no network needed
python build.py --ticker SPY           # live delayed quotes via yfinance
python build.py --ticker QQQ --save-csv qqq.csv   # keep a snapshot
python build.py --csv qqq.csv --ticker QQQ --spot 512.30 --asof 2026-12-10

open output/dashboard.html
python -m pytest -q
```

Options: `--rate` (risk-free rate, default 0.04), `--expiries` (how many live expiries to load,
spaced evenly in log time, default 12), `--out`.

## Offline dashboards

```bash
pip install "plotly==5.24.1"           # ships Plotly.js 2.35.2, the version the page is written for
python build.py --offline              # embeds Plotly.js and the font
python build.py --plotly-js path/to/plotly-2.35.2.min.js   # or embed a copy you already have
```

The offline file is about 4.7 MB instead of about 90 KB, makes no network requests, and can be
emailed, archived or opened on a machine with no internet. The font comes from
`voldash/fonts/` (SIL Open Font License, see `voldash/fonts/OFL.txt`). Only Plotly.js 2.x is
accepted, because 3.x drops APIs the page uses.

## Method

| Step | What it does | Why |
|---|---|---|
| Forward | `F = K + (C − P) / D` at the three strikes where calls and puts are closest in price, then the median | Dividends and borrow sit inside the forward, so no dividend yield has to be guessed |
| Quote filter | Out-of-the-money side only (puts below F, calls above), bid > 0, spread ≤ 60% of mid | ITM quotes are wide and carry little vol information |
| Implied vol | Safeguarded Newton on the Black-76 price, from a Brenner–Subrahmanyam start; bisection whenever a Newton step leaves the bracket | Vectorised over the whole chain at once; always converges and returns NaN for prices that break no-arbitrage bounds |
| Bid/ask IV | The same solver on bid and ask | Shows how much of the smile is signal and how much is spread |
| 25Δ wings | IV interpolated against forward delta N(d1) at 0.25 and 0.75 | Standard desk convention for RR and BF |
| Constant maturity | 30D/90D ATM vol interpolated in total variance σ²T | Keeps forward variance positive between expiries |
| Greeks | Generalised BSM with carry b = ln(F/S)/T; each strike uses the smile IV, so calls and puts share one vol | Consistent with put-call parity |
| Dealer gamma | Γ × OI × 100 × S² × 1%, calls +, puts −; repriced on a spot grid with sticky-strike IV to find the flip | A public convention, not knowledge of real dealer positions |

## Project layout

```
voldash/
  blackscholes.py   pricing, Greeks, implied-vol solver (numpy, vectorised)
  sources.py        yfinance, CSV and simulated chain loaders -> one normalised table
  analytics.py      forwards, smiles, skew metrics, surface grid, gamma exposure
  report.py         payload + HTML rendering, CDN or embedded (--offline) assets
  template.html     the dashboard page (Plotly.js)
  fonts/            Schibsted Grotesk (latin subset, OFL) for offline builds
build.py            command line
tests/              round-trip, parity, finite-difference Greeks, surface recovery
```

## Testing

The simulated chain is priced from a known surface with quote noise and realistic
spreads. The tests check that the pipeline recovers it: forwards within 0.1% and
ATM vol within 0.3 vol points. They also check IV round trips on 5,000 random
options, put-call parity, and Greeks against finite differences.

## Limitations

- yfinance quotes are delayed and sometimes stale or missing outside market hours. Run it during the session for clean smiles.
- European-style pricing. For single stocks with American options, early exercise adds a small bias to deep ITM quotes; using OTM quotes only keeps that effect small.
- The gamma exposure sign convention assumes dealers are long calls and short puts (customers sell calls and buy puts), so calls count + and puts −. Real dealer positioning is not public.
