"""Count-demand distribution helpers (Poisson / Negative Binomial with var = phi * mean)."""
import numpy as np
from scipy import stats


def _dist(mu, phi):
    mu = max(float(mu), 1e-9)
    phi = float(phi)
    if phi <= 1.0005:
        return stats.poisson(mu)
    return stats.nbinom(mu / (phi - 1.0), 1.0 / phi)


def kmax_for(mu, phi, extra=0):
    return int(mu + 12 * np.sqrt(max(phi, 1.0) * mu) + 30 + extra)


def ppf(tau, mu, phi):
    return int(_dist(mu, phi).ppf(tau))


def cond_mean_geq(s, mu, phi):
    """E[D | D >= s]  -- the censoring correction when sales hit the stock limit s."""
    s = int(s)
    ks = np.arange(s, kmax_for(mu, phi, extra=s) + 1)
    p = _dist(mu, phi).pmf(ks)
    tot = p.sum()
    if tot < 1e-300:
        return s + 1.0
    return float((ks * p).sum() / tot)


def expected_units(q, mu, phi):
    """Return (E[leftover units], E[unmet units]) when preparing q units."""
    q = int(q)
    ks = np.arange(0, max(kmax_for(mu, phi), q + 30) + 1)
    p = _dist(mu, phi).pmf(ks)
    waste = float(((q - ks).clip(min=0) * p).sum())
    short = float(((ks - q).clip(min=0) * p).sum())
    return waste, short


def optimal_qty(mu, phi, underage, overage, cap):
    """Newsvendor: smallest q with P(D<=q) >= Cu/(Cu+Co), clipped to the safe batch cap."""
    cr = underage / (underage + overage)
    q = ppf(cr, mu, phi)
    return min(q, int(cap)), q > cap, cr
