import numpy as np
from scipy.optimize import minimize

def compute_delay_candidates(delay_distribution, n_points: int, loss_probability: float) -> tuple[np.ndarray, np.ndarray]:
    """Compute optimal delay candidates that minimize expected wait time.

    Finds n_points delay values by minimizing the expected wait time
    over the given distribution, with the largest candidate placed at
    the loss_probability quantile.

    Parameters
    ----------
    delay_distribution : object
        Any object with callable .cdf(x) and .ppf(q) methods, e.g. a
        scipy.stats frozen distribution or MD1DelayDist.
    n_points : int
        Number of delay candidates to compute. Must be at least 1.
    loss_probability : float
        Quantile level in (0, 1] used to determine the maximum delay
        via ppf.

    Returns
    -------
    delays : np.ndarray, shape (n_points,)
        Candidate delay values in ascending order.
    probabilities : np.ndarray, shape (n_points,)
        Mode probabilities corresponding to each delay candidate.

    Raises
    ------
    TypeError
        If delay_distribution does not have callable .cdf() and .ppf()
        methods.
    ValueError
        If n_points < 1 or loss_probability is not in (0, 1].
    """
    if not callable(getattr(delay_distribution, 'cdf', None)) or not callable(getattr(delay_distribution, 'ppf', None)):
        raise TypeError("delay_distribution must have callable .cdf() and .ppf() methods")
    if n_points < 1:
        raise ValueError(f"n_points must be at least 1, got {n_points}")
    if not (0.0 < loss_probability <= 1.0):
        raise ValueError(f"loss_probability must be in (0, 1], got {loss_probability}")

    F = delay_distribution.cdf
    max_delay = delay_distribution.ppf(loss_probability)

    d_min = float(delay_distribution.ppf(0))
    if not np.isfinite(d_min) or d_min < 0:
        d_min = 0.0

    if n_points == 1:
        delays = np.array([float(max_delay)])
    else:
        def cost(ts_inner):
            ts_full = np.append(ts_inner, max_delay)
            prev = 0.0
            c = 0.0
            for ti in ts_full:
                c += ti * (F(ti) - F(prev))
                prev = ti
            return c

        bounds = [(d_min, float(max_delay))] * (n_points - 1)
        cons = [{"type": "ineq", "fun": lambda x, i=i: x[i+1] - x[i] - 1e-9}
                for i in range(n_points - 2)]
        x0 = np.linspace(d_min, float(max_delay), n_points + 1)[1:-1]
        res = minimize(cost, x0, bounds=bounds, constraints=cons, method='SLSQP')
        delays = np.append(np.sort(res.x), max_delay)

    # Compute the corresponding probabilities
    prev = 0.0
    probabilities = np.zeros_like(delays)
    for i in range(len(delays)):
        probabilities[i] = F(delays[i]) - F(prev)
        prev = delays[i]

    return delays, probabilities
