"""Vectorised Black-Scholes-Merton pricing, Greeks and implied-volatility solver.

Everything is written in terms of the forward F and the discount factor
D = exp(-rT), so dividends and borrow are absorbed into the forward that we
imply from put-call parity rather than guessed as a yield.
"""
from __future__ import annotations

import numpy as np
from scipy.special import ndtr

_INV_SQRT_2PI = 1.0 / np.sqrt(2.0 * np.pi)


def norm_pdf(x):
    return _INV_SQRT_2PI * np.exp(-0.5 * np.asarray(x) ** 2)


def _d1_d2(F, K, T, sigma):
    v = sigma * np.sqrt(T)
    d1 = (np.log(F / K) + 0.5 * v * v) / v
    return d1, d1 - v


def black_price(F, K, T, sigma, D, is_call):
    """Undiscounted-forward Black price times the discount factor D."""
    F, K, T, sigma, D = np.broadcast_arrays(*map(np.asarray, (F, K, T, sigma, D)))
    d1, d2 = _d1_d2(F, K, T, sigma)
    call = D * (F * ndtr(d1) - K * ndtr(d2))
    put = D * (K * ndtr(-d2) - F * ndtr(-d1))
    return np.where(is_call, call, put)


def greeks(S, F, K, T, sigma, D, is_call, r):
    """Spot Greeks under BSM with cost of carry b = ln(F/S)/T.

    Returns a dict of arrays:
      delta  - per $1 move in spot
      gamma  - change in delta per $1 move in spot
      vega   - price change per 1 vol point (0.01)
      theta  - price change per calendar day
    """
    d1, d2 = _d1_d2(F, K, T, sigma)
    carry = F * D / S                      # = exp((b - r) T)
    sqrt_t = np.sqrt(T)
    pdf = norm_pdf(d1)
    b = np.log(F / S) / T

    delta = np.where(is_call, carry * ndtr(d1), carry * (ndtr(d1) - 1.0))
    gamma = carry * pdf / (S * sigma * sqrt_t)
    vega = S * carry * pdf * sqrt_t / 100.0

    decay = -S * carry * pdf * sigma / (2.0 * sqrt_t)
    theta_c = decay - (b - r) * S * carry * ndtr(d1) - r * K * D * ndtr(d2)
    theta_p = decay + (b - r) * S * carry * ndtr(-d1) + r * K * D * ndtr(-d2)
    theta = np.where(is_call, theta_c, theta_p) / 365.0
    return {"delta": delta, "gamma": gamma, "vega": vega, "theta": theta}


def implied_vol(price, F, K, T, D, is_call, tol=1e-8, max_iter=100):
    """Solve for sigma such that black_price(...) == price.

    Safeguarded Newton: each Newton step is kept only if it stays inside the
    current bracket [lo, hi]; otherwise we bisect. Prices outside the
    no-arbitrage bounds return NaN.
    """
    price, F, K, T, D = np.broadcast_arrays(*map(lambda a: np.asarray(a, float),
                                                 (price, F, K, T, D)))
    is_call = np.broadcast_to(np.asarray(is_call, bool), price.shape)

    intrinsic = np.where(is_call, D * np.maximum(F - K, 0.0), D * np.maximum(K - F, 0.0))
    upper = np.where(is_call, D * F, D * K)
    valid = (price > intrinsic + 1e-12) & (price < upper) & (T > 0)

    lo = np.full(price.shape, 1e-4)
    hi = np.full(price.shape, 5.0)
    # Brenner-Subrahmanyam starting guess, good near the money.
    with np.errstate(divide="ignore", invalid="ignore"):
        sigma = np.sqrt(2.0 * np.pi / T) * price / (D * F)
    sigma = np.clip(np.nan_to_num(sigma, nan=0.2), 0.01, 3.0)

    done = ~valid
    for _ in range(max_iter):
        model = black_price(F, K, T, sigma, D, is_call)
        diff = model - price
        done |= np.abs(diff) < tol
        if done.all():
            break
        hi = np.where(diff > 0, sigma, hi)
        lo = np.where(diff <= 0, sigma, lo)
        d1, _ = _d1_d2(F, K, T, sigma)
        vega = D * F * norm_pdf(d1) * np.sqrt(T)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            newton = sigma - diff / vega
        use_newton = (vega > 1e-12) & (newton > lo) & (newton < hi)
        step = np.where(use_newton, newton, 0.5 * (lo + hi))
        sigma = np.where(done, sigma, step)

    return np.where(valid, sigma, np.nan)
