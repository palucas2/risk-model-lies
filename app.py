"""When does your risk model lie? One-page Streamlit app."""
import json

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import data, evaluate, pipeline, var

RESULTS = data.ROOT / "results"
COLOURS = {"A": "#257de0", "B": "#f47230", "C": "#00a888"}
REGIMES = {"total": "All days", "calm": "Calm", "stress": "Stress"}
PERIOD_NAMES = {**REGIMES, "2008": "2008 crisis", "covid": "Covid 2020", "2022": "2022"}
STRESS_SHADE = "rgba(214,120,40,0.18)"
CACHE_SECONDS = 24 * 60 * 60

st.set_page_config(page_title="When does your risk model lie?", layout="wide")


@st.cache_data
def load_results():
    daily = pd.read_csv(RESULTS / "var_daily.csv", index_col="date", parse_dates=True)
    return {
        "daily": daily.iloc[var.WARMUP :],
        "table": pd.read_csv(RESULTS / "evaluation.csv", dtype={"period": str}),
        "sensitivity": pd.read_csv(RESULTS / "threshold_sensitivity.csv", dtype={"period": str}),
        "simulation": pd.read_csv(RESULTS / "simulation_summary.csv"),
        "info": json.loads((RESULTS / "run_info.json").read_text()),
    }


@st.cache_data(ttl=CACHE_SECONDS, show_spinner="Downloading prices...")
def download_market():
    prices = data.clean_prices(data.download_close(data.TICKERS))
    vix = data.download_close([data.VIX_TICKER])[data.VIX_TICKER].dropna()
    pipeline.check_market(prices, vix)
    return prices, vix


# The prices are part of the cache key, so fresh data is never answered with old results.
@st.cache_data(max_entries=20, show_spinner="Estimating the three models. This takes about a minute...")
def compute(weights, prices, vix, source):
    returns = data.portfolio_returns(prices, dict(weights))
    daily, _ = pipeline.build_daily(returns)
    table = pipeline.score(daily, vix)
    if vix is not None:
        daily["vix_stress"] = evaluate.vix_stress(vix, returns.index).astype("Int64")
    return daily.iloc[var.WARMUP :], table


def custom_results(weights):
    """Live computation for user weights. Falls back to synthetic prices if Yahoo fails."""
    try:
        prices, vix = download_market()
        source = "yahoo"
    except Exception as error:  # any failure of the outside service leads to the same fallback
        prices, vix, source = data.load_sample(), None, "synthetic"
        st.warning(
            f"Yahoo Finance data could not be used ({type(error).__name__}). Everything below uses **synthetic sample "
            "data**, not market data. There is no VIX for it, so there is no calm or stress split."
        )
    daily, table = compute(tuple(weights.items()), prices, vix, source)
    if source == "yahoo":
        st.info("Computed just now for your weights, with the same code as the saved results.")
    return daily, table, source


def choose_weights():
    with st.sidebar.form("portfolio"):
        st.subheader("Portfolio weights (%)")
        chosen = {
            ticker: st.number_input(ticker, 0, 100, round(weight * 100), key=f"weight_{ticker}")
            for ticker, weight in data.DEFAULT_WEIGHTS.items()
        }
        submitted = st.form_submit_button("Apply weights")
    if submitted:
        if sum(chosen.values()) == 100:
            st.session_state["weights"] = {ticker: value / 100 for ticker, value in chosen.items()}
        else:
            st.sidebar.error(f"Weights must add up to 100. They add up to {sum(chosen.values())}.")
    return st.session_state.get("weights", data.DEFAULT_WEIGHTS)


def pick(table, model, level, period):
    rows = table[(table.model == model) & (table.level.round(2) == level) & (table.period == period)]
    return None if rows.empty else rows.iloc[0]


def headline(table, model, level, source):
    stress = pick(table, model, level, "stress")
    row, where = (stress, "In stressed markets") if stress is not None else (pick(table, model, level, "total"), "Over all days")
    marker = " (synthetic data)" if source == "synthetic" else ""
    st.title(f"This model promised {1 - level:.0%} bad days. {where}, it got {row['rate']:.1%}.{marker}")
    st.markdown(
        f"**{model}. {pipeline.MODEL_NAMES[model]}**, {int(row['exceedances'])} days worse than its VaR "
        f"out of {int(row['days']):,}, where it promised about {row['expected']:.0f}."
    )


def limits(saved_daily):
    fallback = saved_daily["hmm_fallback"] == 1
    stress = saved_daily["vix_stress"] == 1
    st.warning(
        "**What this can't tell you**\n\n"
        "- VaR says how often losses go past a level, **not how large** they are.\n"
        "- Two regimes are a simplification. The HMM reacts **after** a shock, not before.\n"
        f"- Model C needs {var.MIN_REGIME_RESIDUALS} past days of a regime. On the default portfolio it equals model B "
        f"on {fallback.sum()} days the HMM called stress (mostly 2007 to 2011), including "
        f"{(fallback & stress).sum()} of the {stress.sum()} VIX stress days.\n"
        "- One default portfolio, chosen by the author, made of ETFs that still exist.\n"
        "- At 99% there are few bad days under stress, so the tests have little power.\n"
        "- The VIX threshold of 25 is a choice. Results for 20 and 30 are further down.\n"
        "- Educational tool. Not investment advice."
    )


def stress_bands(daily):
    """One shaded band per run of consecutive stress days."""
    stressed = daily["vix_stress"].fillna(0).astype(bool)
    next_day = pd.Series(daily.index, index=daily.index).shift(-1).fillna(daily.index[-1] + pd.Timedelta(days=1))
    run = (stressed != stressed.shift()).cumsum()
    return [
        {
            "type": "rect", "xref": "x", "yref": "paper", "y0": 0, "y1": 1, "layer": "below",
            "x0": days.index[0], "x1": next_day[days.index[-1]], "fillcolor": STRESS_SHADE, "line": {"width": 0},
        }
        for _, days in stressed[stressed].groupby(run[stressed])
    ]


def chart(daily, level, window):
    if window != "All":
        first, last = evaluate.CRISES[window]
        daily = daily.loc[first:last]
    returns = daily["portfolio"] * 100
    lines = {model: -daily[pipeline.var_column(model, level)] * 100 for model in pipeline.MODEL_NAMES}
    low = min(returns.min(), *(line.min() for line in lines.values()))
    high = returns.max()
    figure = go.Figure()
    if "vix_stress" in daily:
        figure.update_layout(shapes=stress_bands(daily))
        figure.add_scatter(x=[None], y=[None], name="stress (VIX 25+)", mode="markers",
                           marker={"symbol": "square", "size": 12, "color": STRESS_SHADE})
    figure.add_scatter(x=daily.index, y=returns, name="daily return", mode="lines", line={"color": "#9aa0a8", "width": 1})
    for model, line in lines.items():
        label = f"{model}. {pipeline.MODEL_NAMES[model]}"
        figure.add_scatter(x=daily.index, y=line, name=label, mode="lines", line={"color": COLOURS[model], "width": 1.6})
        hits = returns < line
        figure.add_scatter(
            x=daily.index[hits], y=returns[hits], name=f"exceeds {model}", mode="markers",
            marker={"color": COLOURS[model], "size": {"A": 11, "B": 8, "C": 5}[model]},
        )
    figure.update_layout(
        height=480, margin={"l": 0, "r": 0, "t": 10, "b": 0}, hovermode="x unified", 
        xaxis={"type": "date"}, yaxis={"title": "%", "range": [low * 1.05, high * 1.05]},
        legend={"orientation": "h", "y": -0.12},
    )
    st.plotly_chart(figure)


def verdict_table(table, level):
    rows = table[table.level.round(2) == level]
    shown = pd.DataFrame(
        {
            "Model": [f"{m}. {pipeline.MODEL_NAMES[m]}" for m in rows.model],
            "Period": [PERIOD_NAMES[p] for p in rows.period],
            "Days": rows.days,
            "Bad days observed": rows.exceedances,
            "Expected": rows.expected.round(1),
            "Observed rate": [f"{r:.2%}" for r in rows.rate],
            "Verdict": [evaluate.verdict(r.rate, level, r.kupiec_p) for r in rows.itertuples()],
        }
    )
    order = list(PERIOD_NAMES.values())
    shown = shown.sort_values("Period", key=lambda column: column.map(order.index), kind="stable")
    st.dataframe(shown, hide_index=True, height="content")
    st.caption(
        "Verdicts come from the Kupiec test at 5%. Crisis windows are too short for a test, so they are counts only."
    )
    totals = rows[rows.period == "total"]
    with st.expander("Do bad days cluster, and which VaR is better overall?"):
        st.dataframe(
            pd.DataFrame(
                {
                    "Model": [pipeline.MODEL_NAMES[m] for m in totals.model],
                    "Christoffersen p-value": totals.christoffersen_p.map("{:.3f}".format),
                    "Quantile loss x 10,000 (lower is better)": (totals.quantile_loss * 1e4).map("{:.3f}".format),
                }
            ),
            hide_index=True,
        )
        st.caption("A p-value below 0.05 means bad days come in bunches.")


def sensitivity_table(results, level):
    base = results["table"].assign(vix_threshold=evaluate.VIX_THRESHOLD)
    rows = pd.concat([results["sensitivity"], base])
    rows = rows[(rows.level.round(2) == level) & (rows.period == "stress")].sort_values(["vix_threshold", "model"])
    with st.expander("Does the VIX threshold change the answer? (default portfolio)"):
        st.dataframe(
            pd.DataFrame(
                {
                    "VIX threshold": rows.vix_threshold,
                    "Model": [pipeline.MODEL_NAMES[m] for m in rows.model],
                    "Stress days": rows.days,
                    "Observed rate": rows.rate.map("{:.2%}".format),
                    "Verdict": [evaluate.verdict(r.rate, level, r.kupiec_p) for r in rows.itertuples()],
                }
            ),
            hide_index=True,
        )


def simulation_section(summary, level):
    st.header("Test on 100 simulated markets")
    st.markdown(
        "Here the market is invented, so the true regime and the true VaR are known. Each market has 2,500 days, "
        "calm and stressed spells, clustered volatility and fat tails. These results do not depend on your weights."
    )
    rows = summary[summary.level.round(2) == level]
    names = {**pipeline.MODEL_NAMES, "true": "True VaR (reference)"}
    wide = pd.DataFrame(
        {
            "Model": list(names.values()),
            **{
                f"{label}: bad days": [f"{rows[(rows.model == m) & (rows.regime == key)].rate.iloc[0]:.2%}" for m in names]
                for key, label in REGIMES.items()
            },
            "Average gap to true VaR": [
                f"{rows[(rows.model == m) & (rows.regime == 'total')].var_error.iloc[0]:.0%}" for m in names
            ],
        }
    )
    st.dataframe(wide, hide_index=True)
    hmm = rows.iloc[0]
    st.markdown(
        f"The HMM names the right regime on **{hmm.hmm_accuracy:.0%}** of days. Always answering \"calm\" would score "
        f"**{hmm.calm_share:.0%}**. On average across markets, it finds {hmm.hmm_recall:.0%} of stress days, and "
        f"{hmm.hmm_precision:.0%} of its stress alarms are right."
    )
    st.caption(
        "The true VaR is not exactly on target on stress days: it knows yesterday's regime but not today's, "
        "and these rows are picked by today's."
    )


def main():
    results = load_results()
    weights = choose_weights()
    st.sidebar.header("View")
    level = st.sidebar.radio("VaR level", var.LEVELS, index=1, format_func=lambda value: f"{value:.0%}")
    model = st.sidebar.radio(
        "Model in the headline", list(pipeline.MODEL_NAMES), format_func=pipeline.MODEL_NAMES.get
    )

    top = st.container()
    if weights == data.DEFAULT_WEIGHTS:
        daily, table, source = results["daily"], results["table"], "saved"
    else:
        daily, table, source = custom_results(weights)

    with top:
        headline(table, model, level, source)
    mix = ", ".join(f"{ticker} {weight:.0%}" for ticker, weight in weights.items() if weight)
    st.caption(f"Portfolio: {mix}. Forecasts from {daily.index[0]:%d %b %Y} to {daily.index[-1]:%d %b %Y}.")
    limits(results["daily"])

    st.header("Returns against the three VaR")
    windows = ["All"] + [name for name, (first, last) in evaluate.CRISES.items() if len(daily.loc[first:last])]
    if "vix_stress" not in daily:
        windows = ["All"]  # synthetic dates are not the real crises
    window = st.radio("Zoom", windows, horizontal=True, format_func=lambda name: PERIOD_NAMES.get(name, name))
    shading = " Shaded days are stress days." if "vix_stress" in daily else ""
    st.caption("A dot is a day worse than that model's VaR." + shading)
    chart(daily, level, window)

    st.header("Promised against observed")
    verdict_table(table, level)
    sensitivity_table(results, level)
    simulation_section(results["simulation"], level)

    st.divider()
    st.caption(
        ("Synthetic sample prices, not market data. " if source == "synthetic"
         else "Adjusted prices from Yahoo Finance; VIX for evaluation only. ")
        + "No forecast uses data from its own day or later. "
        "Code: https://github.com/palucas2/risk-model-lies"
    )


if __name__ == "__main__":  # Streamlit runs the script under this name
    main()
