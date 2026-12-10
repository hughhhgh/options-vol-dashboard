import datetime as dt
import re

import numpy as np
import pandas as pd
import pytest

from voldash import analytics, blackscholes as bs, report, sources

ASOF = dt.date(2026, 12, 10)


def test_iv_round_trip_across_strikes_and_tenors():
    rng = np.random.default_rng(0)
    n = 5000
    F = 100.0
    K = F * np.exp(rng.uniform(-0.6, 0.4, n))
    T = rng.uniform(2 / 365, 2.0, n)
    sigma = rng.uniform(0.05, 1.2, n)
    D = np.exp(-0.04 * T)
    is_call = rng.random(n) < 0.5
    price = bs.black_price(F, K, T, sigma, D, is_call)
    # Skip prices too close to intrinsic to carry information at double precision.
    intrinsic = np.where(is_call, D * np.maximum(F - K, 0), D * np.maximum(K - F, 0))
    ok = price - intrinsic > 1e-6
    iv = bs.implied_vol(price[ok], F, K[ok], T[ok], D[ok], is_call[ok])
    assert np.isnan(iv).mean() < 0.001
    # The solver stops on price error, so check repricing everywhere...
    repriced = bs.black_price(F, K[ok], T[ok], iv, D[ok], is_call[ok])
    assert np.nanmax(np.abs(repriced - price[ok])) < 1e-7
    # ...and vol error wherever vega is large enough for vol to be well defined.
    vega = D[ok] * F * bs.norm_pdf(np.log(F / K[ok]) / (sigma[ok] * np.sqrt(T[ok]))
                                   + 0.5 * sigma[ok] * np.sqrt(T[ok])) * np.sqrt(T[ok])
    big = vega > 0.01
    assert np.nanmax(np.abs(iv[big] - sigma[ok][big])) < 1e-6


def test_iv_rejects_arbitrage_prices():
    iv = bs.implied_vol([0.5, 200.0], 100, 90, 0.5, 1.0, True)  # below intrinsic, above F
    assert np.isnan(iv).all()


def test_put_call_parity():
    F, K, T, s, D = 105.0, np.array([80, 100, 130.0]), 0.75, 0.3, 0.97
    c = bs.black_price(F, K, T, s, D, True)
    p = bs.black_price(F, K, T, s, D, False)
    assert np.allclose(c - p, D * (F - K))


def test_greeks_match_finite_differences():
    S, r, q, T, K, s = 100.0, 0.04, 0.01, 0.5, 95.0, 0.25
    def price(S_, T_=T):
        F = S_ * np.exp((r - q) * T_)
        return float(bs.black_price(F, K, T_, s, np.exp(-r * T_), True))
    F = S * np.exp((r - q) * T)
    g = bs.greeks(S, F, K, T, s, np.exp(-r * T), True, r)
    h = 1e-3
    assert g["delta"] == pytest.approx((price(S + h) - price(S - h)) / (2 * h), rel=1e-5)
    assert g["gamma"] == pytest.approx((price(S + h) - 2 * price(S) + price(S - h)) / h**2, rel=1e-3)
    assert g["theta"] == pytest.approx(price(S, T - 1 / 365) - price(S), rel=2e-2)


@pytest.fixture(scope="module")
def demo():
    return analytics.analyse(sources.simulated(asof=ASOF), r=0.04)


def test_recovers_forward_and_atm_vol_from_noisy_quotes(demo):
    e = demo.expiries
    true_F = 600 * np.exp((0.04 - 0.013) * e["T"])
    true_atm = 0.17 - 0.04 * np.exp(-e["T"] / 0.25)
    assert np.max(np.abs(e["forward"] - true_F) / true_F) < 1e-3
    assert np.max(np.abs(e["atm_iv"] - true_atm)) < 0.003     # within 0.3 vol points


def test_skew_signs_and_term_structure(demo):
    s = demo.summary
    assert (demo.expiries["rr25"] < 0).all()                  # equity-style put skew
    assert (demo.expiries["bf25"] > 0).all()                  # convex smile
    assert s["slope"] > 0                                      # contango built into the demo
    assert 0.12 < s["atm30"] < 0.16


def test_bid_ask_iv_brackets_mid(demo):
    sm = demo.smile.dropna(subset=["iv_bid", "iv_ask"])
    assert ((sm["iv_bid"] <= sm["iv"] + 1e-12) & (sm["iv"] <= sm["iv_ask"] + 1e-12)).all()


def test_gamma_flip_is_a_root_of_the_profile(demo):
    flip = demo.summary["flip"]
    p = demo.gex_profile
    assert p["spot"].min() < flip < p["spot"].max()
    assert abs(np.interp(flip, p["spot"], p["gex"])) < 0.05 * p["gex"].abs().max()


def test_constant_maturity_outside_range_is_nan(demo):
    assert np.isnan(analytics.constant_maturity(demo.expiries, 1))
    assert np.isnan(analytics.constant_maturity(demo.expiries, 2000))


def test_csv_round_trip(tmp_path):
    chain = sources.simulated(asof=ASOF)
    path = tmp_path / "chain.csv"
    chain.quotes.to_csv(path, index=False)
    again = sources.from_csv(str(path), "demo", 600.0, ASOF)
    a, b = analytics.analyse(chain), analytics.analyse(again)
    pd.testing.assert_frame_equal(a.expiries, b.expiries)


def test_pick_expiries_spreads_out_long_lists():
    exps = [ASOF + dt.timedelta(days=d) for d in range(1, 400, 3)]
    picked = sources._pick_expiries(exps, ASOF, 10)
    assert 5 <= len(picked) <= 10 and picked == sorted(picked)


FAKE_PLOTLY = "/**\n* plotly.js v2.35.2\n*/\nwindow.Plotly={newPlot(){}};// </script> inside a string\n"


def test_default_render_uses_cdn(demo, tmp_path):
    html = report.render(demo, tmp_path / "d.html").read_text(encoding="utf-8")
    assert "cdn.plot.ly/plotly-2.35.2.min.js" in html
    assert "fonts.googleapis.com" in html
    assert "<!--__" not in html and "/*__DATA__*/" not in html


def test_offline_render_has_no_network_references(demo, tmp_path):
    js = tmp_path / "plotly.min.js"
    js.write_text(FAKE_PLOTLY, encoding="utf-8")
    html = report.render(demo, tmp_path / "d.html", offline=True,
                         plotly_path=js).read_text(encoding="utf-8")
    assert "window.Plotly" in html and "@font-face" in html
    assert re.search(r'(src|href)\s*=\s*"https?:', html) is None
    assert "url(http" not in html
    # the embedded script cannot close its own <script> tag early
    assert html.lower().count("</script>") == html.lower().count("<script")


def test_offline_rejects_wrong_plotly(tmp_path):
    bad = tmp_path / "x.js"
    bad.write_text("/* plotly.js v3.0.1 */", encoding="utf-8")
    with pytest.raises(report.OfflineError):
        report.plotly_js(bad)
    bad.write_text("console.log(1)", encoding="utf-8")
    with pytest.raises(report.OfflineError):
        report.plotly_js(bad)
