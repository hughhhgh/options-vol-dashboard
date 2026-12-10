"""Build the volatility dashboard.

    python build.py                      # simulated demo chain
    python build.py --ticker SPY         # live delayed quotes via yfinance
    python build.py --csv chain.csv --ticker XYZ --spot 123.45
"""
import argparse
import datetime as dt

from voldash import analytics, report, sources


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ticker", help="underlying to fetch live via yfinance")
    ap.add_argument("--csv", help="load a saved chain instead (needs --ticker and --spot)")
    ap.add_argument("--spot", type=float, help="spot price for --csv")
    ap.add_argument("--asof", type=dt.date.fromisoformat, help="pricing date, YYYY-MM-DD (default today)")
    ap.add_argument("--rate", type=float, default=0.04, help="risk-free rate, decimal (default 0.04)")
    ap.add_argument("--expiries", type=int, default=12, help="max expiries to load live")
    ap.add_argument("--out", default="output/dashboard.html")
    ap.add_argument("--save-csv", help="also save the raw quotes to this CSV")
    a = ap.parse_args()

    if a.csv:
        if not (a.ticker and a.spot):
            ap.error("--csv needs --ticker and --spot")
        chain = sources.from_csv(a.csv, a.ticker, a.spot, a.asof)
    elif a.ticker:
        chain = sources.from_yfinance(a.ticker, a.expiries)
    else:
        chain = sources.simulated(asof=a.asof, r=a.rate)

    if a.save_csv:
        chain.quotes.to_csv(a.save_csv, index=False)

    result = analytics.analyse(chain, r=a.rate)
    out = report.render(result, a.out)
    print(analytics.headline(result))
    print(f"{len(chain.quotes)} quotes, {len(result.smile)} used in smiles, "
          f"{len(result.expiries)} expiries -> {out}")


if __name__ == "__main__":
    main()
