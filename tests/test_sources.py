"""Loader tests. yfinance is replaced by a fake module, so nothing touches the network."""
import datetime as dt
import sys
import types

import numpy as np
import pandas as pd
import pytest

from voldash import sources

ASOF = dt.date(2026, 12, 10)


# ------------------------------------------------------------------ yfinance
class FakeTicker:
    """Mimics the slice of yfinance.Ticker that from_yfinance uses."""

    def __init__(self, symbol, expiries, spot=101.5, fast_info_fails=False):
        self.symbol = symbol
        self.options = tuple(e.isoformat() for e in expiries)
        self._spot = spot
        self._fast_info_fails = fast_info_fails
        self.requested = []

    @property
    def fast_info(self):
        if self._fast_info_fails:
            raise KeyError("last_price")
        return {"last_price": self._spot}

    def history(self, period):
        assert period == "5d"
        return pd.DataFrame({"Close": [self._spot - 1, self._spot]})

    def option_chain(self, date):
        self.requested.append(date)
        side = lambda bump: pd.DataFrame({
            "strike": [90, 100, 110],
            "bid": [1.0 + bump, 2.0 + bump, 3.0 + bump],
            "ask": [1.2 + bump, 2.2 + bump, 3.2 + bump],
            "volume": [5.0, np.nan, 7.0],
            "openInterest": [100.0, 200.0, np.nan],
            "impliedVolatility": [0.2, 0.2, 0.2],     # extra columns must be ignored
        })
        return types.SimpleNamespace(calls=side(0.0), puts=side(0.5))


@pytest.fixture
def fake_yf(monkeypatch):
    """Install a fake yfinance module; returns a dict to configure it and read back the ticker."""
    state = {"expiries": [ASOF + dt.timedelta(days=d) for d in (7, 14, 30)], "kwargs": {}}
    mod = types.ModuleType("yfinance")

    def Ticker(symbol):
        state["ticker"] = FakeTicker(symbol, state["expiries"], **state["kwargs"])
        return state["ticker"]

    mod.Ticker = Ticker
    monkeypatch.setitem(sys.modules, "yfinance", mod)

    class FixedDate(dt.date):
        @classmethod
        def today(cls):
            return ASOF

    monkeypatch.setattr(sources.dt, "date", FixedDate)
    return state


def test_yfinance_normalises_chain(fake_yf):
    chain = sources.from_yfinance("spy")
    q = chain.quotes
    assert chain.ticker == "SPY"
    assert chain.spot == 101.5
    assert chain.asof == ASOF
    assert not chain.simulated
    assert list(q.columns) == sources.COLUMNS
    assert len(q) == 3 * 2 * 3                                  # expiries x types x strikes
    assert set(q["type"]) == {"C", "P"}
    assert sorted(q["expiry"].unique()) == fake_yf["expiries"]
    assert all(type(e) is not pd.Timestamp for e in q["expiry"])
    # Missing volume / open interest become 0 rather than NaN.
    assert not q[["volume", "oi"]].isna().any().any()
    assert (q.loc[q["strike"] == 100, "volume"] == 0).all()
    assert (q.loc[q["strike"] == 110, "oi"] == 0).all()
    # Calls and puts keep their own quotes.
    puts = q[q["type"] == "P"]
    assert np.allclose(puts.loc[puts["strike"] == 90, "bid"], 1.5)


def test_yfinance_falls_back_to_history_for_spot(fake_yf):
    fake_yf["kwargs"] = {"fast_info_fails": True, "spot": 250.0}
    assert sources.from_yfinance("QQQ").spot == 250.0


def test_yfinance_only_fetches_picked_expiries(fake_yf):
    # Weekly expiries out past the 400-day window, plus one already expired today.
    fake_yf["expiries"] = [ASOF] + [ASOF + dt.timedelta(days=d) for d in range(2, 500, 7)]
    chain = sources.from_yfinance("SPY", max_expiries=8)
    requested = [dt.date.fromisoformat(d) for d in fake_yf["ticker"].requested]
    assert len(requested) == 8
    assert all(1 <= (e - ASOF).days <= 400 for e in requested)
    assert sorted(chain.quotes["expiry"].unique()) == requested


# ----------------------------------------------------------------------- CSV
def _write(tmp_path, df):
    path = tmp_path / "chain.csv"
    df.to_csv(path, index=False)
    return str(path)


def _rows():
    return pd.DataFrame({
        "expiry": ["2027-01-15", "2027-01-15"], "strike": [100.0, 100.0], "type": ["C", "P"],
        "bid": [5.0, 4.0], "ask": [5.2, 4.2], "volume": [10, 12], "oi": [300, 400],
    })


def test_csv_parses_dates_and_orders_columns(tmp_path):
    df = _rows()
    df["note"] = "extra column"
    path = _write(tmp_path, df[["note", "oi", *reversed(sources.COLUMNS[:-1])]])
    chain = sources.from_csv(path, "xyz", 123.45, ASOF)
    assert chain.ticker == "XYZ"
    assert chain.spot == 123.45
    assert chain.asof == ASOF
    assert chain.source == f"CSV: {path}"
    assert list(chain.quotes.columns) == sources.COLUMNS
    assert chain.quotes["expiry"].tolist() == [dt.date(2027, 1, 15)] * 2


def test_csv_missing_columns_raises(tmp_path):
    path = _write(tmp_path, _rows().drop(columns=["oi", "bid"]))
    with pytest.raises(ValueError, match=r"\['bid', 'oi'\]"):
        sources.from_csv(path, "XYZ", 100.0, ASOF)


def test_csv_asof_defaults_to_today(tmp_path):
    chain = sources.from_csv(_write(tmp_path, _rows()), "XYZ", 100.0)
    assert chain.asof == dt.date.today()


# ------------------------------------------------------------------ expiries
@pytest.mark.parametrize("weekday", range(7))
def test_demo_has_twelve_expiries_whatever_the_weekday(weekday):
    asof = dt.date(2026, 12, 7) + dt.timedelta(days=weekday)   # Mon..Sun
    exps = sorted(sources.simulated(asof=asof).quotes["expiry"].unique())
    assert len(exps) == 12
    assert all(e.weekday() == 4 and e > asof for e in exps)


def test_pick_expiries_returns_exactly_max_n_when_available():
    # Dense short end: log-spaced targets used to collide on the same date there.
    exps = [ASOF + dt.timedelta(days=d) for d in [1, 2, 3, 4, 5, 6, 7, 14, 21, 28, 60, 120, 240, 365]]
    for n in range(2, len(exps) + 1):
        picked = sources._pick_expiries(exps, ASOF, n)
        assert len(picked) == n and picked == sorted(picked)
