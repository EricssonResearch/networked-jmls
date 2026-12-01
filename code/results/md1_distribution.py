"""M/D/1-based delay distribution for the multi-hypothesis control framework.

Provides MD1DelayDist which models the delay X = total_delay,
where total_delay = d_min + W*d_min and W is the M/D/1 waiting time.

X has support [0, inf) with a point mass (1-U) at 0 and continuous density
for X > 0.  The CDF satisfies F(0) = 1-U, which means compute_delay_candidates
sees a nonzero F at the origin and places candidates in the continuous part.

After calling compute_delay_candidates, correct ps[0] to include the point mass:
    ps[0] = float(dist.cdf(delays[0]))

Usage:
    dist = MD1DelayDist(utilisation=0.8, d_min=0.005)
    delays, ps = compute_delay_candidates(dist, 5, 0.99)
    # Channel delay in simulation: dist.rvs()
"""
import math
import numpy as np
from scipy.optimize import brentq
from scipy.special import gammaln
from scipy.interpolate import interp1d


def _find_a_prime(a: float) -> float:
    target = a * math.exp(-a)
    return brentq(lambda x: x * math.exp(-x) - target, 1.0001, 50.0)


def _md1_cdf_w(w: float, a: float) -> float:
    """CDF of M/D/1 waiting time W in units of service time D."""
    if w < 0:
        return 0.0
    if w == 0:
        return 1.0 - a
    z = a * w
    if int(z / a) > 20 or z > 15:
        ap = _find_a_prime(a)
        return 1.0 - (1 - a) / (ap - 1) * math.exp(-z * (ap - a) / a)
    t = a
    n = int(z / t)
    total = 0.0
    for k in range(n + 1):
        u = z - k * t
        if k == 0:
            total += math.exp(u)
        elif u == 0.0:
            pass
        else:
            log_term = u + k * math.log(abs(u)) - gammaln(k + 1)
            total += ((-1) ** k) * math.exp(log_term)
    val = (1 - a) * total
    return min(max(val, 0.0), 1.0)


class MD1DelayDist:
    """Total delay distribution for M/D/1 model (d_min + queueing delay).

    The CDF has a jump at d_min: F(d_min) = 1-U (point mass from zero queueing delay).
    compute_delay_candidates works because F(d_min) > 0 gives the optimizer a
    nonzero cost at the origin, pushing candidates into the continuous part.

    Attributes:
        U: utilisation
        d_min: minimum transmission delay (service time)
    """

    def __init__(self, utilisation: float, d_min: float):
        self.U = utilisation
        self.d_min = d_min
        self._ap = _find_a_prime(utilisation)
        self._build_tables()

    def _build_tables(self) -> None:
        w_max = self._tail_percentile_w(0.99999)
        x_max = w_max * self.d_min + self.d_min
        n_pts = 10000
        x_vals = np.linspace(self.d_min, x_max, n_pts)
        cdf_vals = np.array([self._cdf_scalar(x) for x in x_vals])
        pdf_vals = np.array([self._pdf_scalar(x) for x in x_vals])

        self._x_grid = x_vals
        self._cdf_interp = interp1d(x_vals, cdf_vals, bounds_error=False,
                                    fill_value=(0.0, 1.0))
        self._pdf_interp = interp1d(x_vals, pdf_vals, bounds_error=False,
                                    fill_value=0.0)
        # PPF on strictly increasing part
        mask = np.diff(cdf_vals, prepend=-1) > 0
        self._ppf_interp = interp1d(cdf_vals[mask], x_vals[mask],
                                    bounds_error=False,
                                    fill_value=(self.d_min, x_vals[-1]))

    def _tail_percentile_w(self, p: float) -> float:
        if p <= 1 - self.U:
            return 0.0
        target = 1 - p
        ap = self._ap
        a = self.U
        z_p = (a / (ap - a)) * math.log((1 - a) / ((ap - 1) * max(target, 1e-15)))
        return z_p / a

    def _cdf_scalar(self, x: float) -> float:
        """CDF of total delay. F(d_min) = 1-U."""
        if x < self.d_min:
            return 0.0
        return _md1_cdf_w((x - self.d_min) / self.d_min, self.U)

    def _pdf_scalar(self, x: float) -> float:
        """PDF of total delay (continuous part only, for x > d_min)."""
        if x <= self.d_min:
            return 0.0
        h = self.d_min * 1e-6
        excess = x - self.d_min
        return max((_md1_cdf_w((excess + h) / self.d_min, self.U) -
                    _md1_cdf_w((excess - h) / self.d_min, self.U)) / (2 * h), 0.0)

    def cdf(self, x: float | np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        return self._cdf_interp(x)

    def pdf(self, x: float | np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        return self._pdf_interp(x)

    def ppf(self, q: float | np.ndarray) -> np.ndarray:
        q = np.asarray(q, dtype=float)
        return self._ppf_interp(q)

    def mean(self) -> float:
        """Mean total delay = d_min + U*d_min / (2*(1-U))."""
        return self.d_min + self.U * self.d_min / (2 * (1 - self.U))

    def rvs(self, size: int | None = None, rng: np.random.Generator | None = None) -> float | np.ndarray:
        """Generate random samples of total delay via inverse-transform."""
        if rng is None:
            rng = np.random.default_rng()
        if size is None:
            return float(self.ppf(rng.random()))
        return self.ppf(rng.random(size))
