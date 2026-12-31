"""Simulated markets where the regime and the true VaR are known."""
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import t as student_t

from src import var

DAYS = 2500
SEEDS = range(100)
MEAN = 0.0003
BASE_VOL = np.array([0.007, 0.018])  # calm, stress
TRANSITION = np.array([[0.99, 0.01], [0.05, 0.95]])
ALPHA, BETA = 0.08, 0.90
DOF = 5
SHOCK_SCALE = np.sqrt((DOF - 2) / DOF)  # gives Student-t shocks a variance of 1


def _mixture_quantile(tail, probabilities):
    """Quantile of the calm/stress mixture when h = 1 and the mean is 0."""
    scales = BASE_VOL * SHOCK_SCALE

    def excess(x):
        return float(probabilities @ student_t.cdf(x / scales, DOF)) - tail

    return brentq(excess, -1.0, 0.0, xtol=1e-12)


def random_inputs(seed, days=DAYS):
    """The only randomness of a market: one shock and one regime draw per day."""
    rng = np.random.default_rng(seed)
    shocks = rng.standard_t(DOF, size=days) * SHOCK_SCALE
    return shocks, rng.random(days)


def simulate_market(seed, days=DAYS):
    return build_market(*random_inputs(seed, days))


def build_market(shocks, draws):
    """Returns, true regime and true VaR (knows the past, not today's regime)."""
    days = len(shocks)
    states = np.zeros(days, dtype=int)
    variance = np.ones(days)
    for day in range(1, days):
        previous = states[day - 1]
        states[day] = previous if draws[day] < TRANSITION[previous, previous] else 1 - previous
        variance[day] = (1 - ALPHA - BETA) + variance[day - 1] * (ALPHA * shocks[day - 1] ** 2 + BETA)

    scale = np.sqrt(variance)
    previous_states = np.concatenate([[0], states[:-1]])
    columns = {"portfolio": MEAN + BASE_VOL[states] * scale * shocks, "stress": states == 1}
    for level in var.LEVELS:
        quantiles = np.array([_mixture_quantile(1 - level, row) for row in TRANSITION])
        columns[f"var_true_{level * 100:.0f}"] = -(MEAN + scale * quantiles[previous_states])
    index = pd.RangeIndex(days, name="day")
    return pd.DataFrame(columns, index=index)


def score_market(seed, days=DAYS):
    """Run models A, B, C on one market and compare them with the truth."""
    market = simulate_market(seed, days)
    returns = market["portfolio"]
    hmm = var.hmm_garch_var(returns)
    forecasts = {"A": var.historical_var(returns), "B": var.garch_var(returns).var, "C": hmm.var}

    scored = slice(var.WARMUP, None)
    stress = market["stress"].iloc[scored].to_numpy()
    predicted = hmm.stress_probability.iloc[scored].to_numpy() > var.STRESS_THRESHOLD
    detection = {
        "hmm_accuracy": float(np.mean(predicted == stress)),
        "hmm_recall": float((predicted & stress).sum() / max(stress.sum(), 1)),  # stress days found
        "hmm_precision": float((predicted & stress).sum() / max(predicted.sum(), 1)),  # alarms that were right
    }
    observed = returns.iloc[scored].to_numpy()
    regimes = {"total": np.ones(len(stress), bool), "calm": ~stress, "stress": stress}

    rows = []
    for level in var.LEVELS:
        truth = market[f"var_true_{level * 100:.0f}"].iloc[scored].to_numpy()
        estimates = {name: frame[level].iloc[scored].to_numpy() for name, frame in forecasts.items()}
        for name, estimate in {**estimates, "true": truth}.items():
            for regime, mask in regimes.items():
                if not mask.any():
                    continue
                rows.append(
                    {
                        "seed": seed,
                        "model": name,
                        "level": level,
                        "regime": regime,
                        "days": int(mask.sum()),
                        "exceedances": int(np.sum(observed[mask] < -estimate[mask])),
                        "var_error": float(np.mean(np.abs(estimate[mask] - truth[mask]) / truth[mask])),
                        **detection,
                        "calm_share": float(np.mean(~stress)),
                    }
                )
    return pd.DataFrame(rows)


def summarise(rows):
    """Pool exceedances over markets and show how much markets differ."""
    rows = rows.assign(rate=rows.exceedances / rows.days, error_days=rows.var_error * rows.days)
    groups = rows.groupby(["model", "level", "regime"])
    summary = groups.agg(
        markets=("seed", "nunique"),
        days=("days", "sum"),
        exceedances=("exceedances", "sum"),
        rate_p10=("rate", lambda x: x.quantile(0.10)),
        rate_p90=("rate", lambda x: x.quantile(0.90)),
        error_days=("error_days", "sum"),
        hmm_accuracy=("hmm_accuracy", "mean"),
        hmm_recall=("hmm_recall", "mean"),
        hmm_precision=("hmm_precision", "mean"),
        calm_share=("calm_share", "mean"),
    )
    summary.insert(3, "rate", summary.exceedances / summary.days)
    summary["var_error"] = summary.pop("error_days") / summary.days
    return summary.reset_index()
