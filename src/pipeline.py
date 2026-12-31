"""From portfolio returns to VaR series and scores. Shared by run_all.py and the app."""
import pandas as pd

from src import evaluate, var

MODEL_NAMES = {"A": "Historical", "B": "GARCH", "C": "HMM + GARCH"}


def var_column(model, level):
    return f"var_{model.lower()}_{level * 100:.0f}"


def check_market(prices, vix):
    """Refuse downloaded data that cannot be modelled or scored."""
    if len(prices) <= var.WARMUP + 1:
        raise ValueError(f"Only {len(prices)} days of prices; more than {var.WARMUP + 1} are needed")
    missing = prices.index.difference(vix.index)
    if len(missing):
        raise ValueError(f"No VIX for {len(missing)} trading days")


def build_daily(returns):
    """Daily table with the three VaR series, and facts about the run."""
    garch = var.garch_var(returns)
    hmm = var.hmm_garch_var(returns)
    frames = {"A": var.historical_var(returns), "B": garch.var, "C": hmm.var}
    daily = pd.concat(
        [returns]
        + [frame.rename(columns=lambda level, model=model: var_column(model, level)) for model, frame in frames.items()]
        + [hmm.stress_probability.rename("hmm_stress_probability"), hmm.fallback.astype(int)],
        axis=1,
    )
    info = {
        "first_return": str(returns.index[0].date()),
        "first_forecast": str(returns.index[var.WARMUP].date()),
        "last_date": str(returns.index[-1].date()),
        "forecast_days": int(len(returns) - var.WARMUP),
        "garch_refits": garch.refits,
        "garch_failed_refits": garch.failed_refits,
        "hmm_refits": hmm.hmm_refits,
        "hmm_failed_refits": hmm.hmm_failed_refits,
        "hmm_fallback_days": int(hmm.fallback.sum()),
        "hmm_stress_days": int((hmm.stress_probability > var.STRESS_THRESHOLD).sum()),
    }
    return daily, info


def score(daily, vix=None, threshold=evaluate.VIX_THRESHOLD):
    """Evaluation table from the first forecast on. Without a VIX, all days only."""
    scored = daily.index[var.WARMUP :]
    forecasts = {
        (model, level): daily.loc[scored, var_column(model, level)] for model in MODEL_NAMES for level in var.LEVELS
    }
    returns = daily.loc[scored, "portfolio"]
    if vix is None:
        no_regime = pd.Series(False, index=scored)
        table = evaluate.evaluate(returns, forecasts, no_regime)
        return table[table.period == "total"].reset_index(drop=True)
    stress = evaluate.vix_stress(vix, daily.index, threshold)
    return evaluate.evaluate(returns, forecasts, stress.loc[scored])
