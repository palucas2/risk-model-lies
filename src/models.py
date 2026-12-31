"""GARCH(1,1), 2-state Gaussian HMM and its forward filter.

The fitting steps are adapted from the author's earlier project (~/backtest/models.py).
"""
from typing import NamedTuple

import numpy as np
from arch import arch_model
from hmmlearn.hmm import GaussianHMM


class GarchParams(NamedTuple):
    mu: float
    omega: float
    alpha: float
    beta: float


def fit_garch(values):
    """Fit on past returns in percent. Returns (params, converged)."""
    model = arch_model(values, mean="Constant", vol="Garch", p=1, q=1, dist="normal", rescale=False)
    result = model.fit(disp="off", show_warning=False)
    names = ("mu", "omega", "alpha[1]", "beta[1]")
    params = GarchParams(*(float(result.params[name]) for name in names))
    return params, result.convergence_flag == 0


def garch_variances(values, params, initial):
    """Variance of each day, plus one forecast for the day after the last value.

    Element s depends only on values before s.
    """
    variances = np.empty(len(values) + 1)
    variances[0] = initial
    for s, value in enumerate(values):
        shock = value - params.mu
        variances[s + 1] = params.omega + params.alpha * shock**2 + params.beta * variances[s]
    return variances


class HmmParams(NamedTuple):
    start: np.ndarray
    transition: np.ndarray
    means: np.ndarray
    variances: np.ndarray


def fit_hmm(values):
    """Fit 2 states on past returns in percent. Returns (params, stress_state, converged)."""
    model = GaussianHMM(
        n_components=2, covariance_type="diag", n_iter=500, tol=1e-3, random_state=42, min_covar=1e-4
    )
    model.fit(values.reshape(-1, 1))
    params = HmmParams(
        start=model.startprob_.copy(),
        transition=model.transmat_.copy(),
        means=model.means_.ravel().copy(),
        variances=np.array([np.ravel(cov)[0] for cov in model.covars_]),
    )
    history = model.monitor_.history
    converged = len(history) >= 2 and abs(history[-1] - history[-2]) < model.tol
    return params, int(np.argmax(params.variances)), converged


def forward_filter(values, params):
    """State probabilities using the past only (hmmlearn's predict_proba uses the future too).

    filtered[t] = P(state at t | values up to t)
    predicted[t] = P(state at t | values before t), with one extra row for the next day
    """
    log_density = -0.5 * (
        np.log(2 * np.pi * params.variances) + (values[:, None] - params.means) ** 2 / params.variances
    )
    # Scaling each row by its largest value avoids underflow and cancels in the normalisation.
    density = np.exp(log_density - log_density.max(axis=1, keepdims=True))

    filtered = np.empty((len(values), len(params.start)))
    predicted = np.empty((len(values) + 1, len(params.start)))
    predicted[0] = params.start
    for t in range(len(values)):
        joint = predicted[t] * density[t]
        filtered[t] = joint / joint.sum()
        predicted[t + 1] = filtered[t] @ params.transition
    return filtered, predicted
