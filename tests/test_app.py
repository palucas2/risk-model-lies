import socket

import pandas as pd
import pytest
import yfinance
from streamlit.testing.v1 import AppTest

from src import data

APP = str(data.ROOT / "app.py")


def all_text(app):
    elements = [*app.title, *app.header, *app.subheader, *app.markdown, *app.warning, *app.info, *app.caption]
    return "\n".join(str(element.value) for element in elements)


@pytest.fixture
def no_internet(monkeypatch):
    def refuse(*args, **kwargs):
        raise OSError("network disabled in tests")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(yfinance, "download", refuse)


def test_app_starts_without_internet_and_reads_results(no_internet):
    app = AppTest.from_file(APP, default_timeout=60).run()

    table = pd.read_csv(data.ROOT / "results" / "evaluation.csv")
    stress = table[(table.model == "A") & (table.level == 0.99) & (table.period == "stress")].iloc[0]
    assert not app.exception
    assert f"In stressed markets, it got {stress['rate']:.1%}" in all_text(app)
    assert "What this can't tell you" in all_text(app)


def test_custom_weights_fall_back_to_synthetic_data_and_say_so(no_internet):
    app = AppTest.from_file(APP, default_timeout=180).run()

    for ticker, weight in {"SPY": 60, "EFA": 0, "IWM": 0, "TLT": 40, "GLD": 0}.items():
        app.number_input(key=f"weight_{ticker}").set_value(weight)
    app.button[0].click().run()

    assert not app.exception
    assert "synthetic" in all_text(app).lower()
    assert "stressed markets" not in app.title[0].value


def test_weights_that_do_not_sum_to_100_are_refused(no_internet):
    app = AppTest.from_file(APP, default_timeout=60).run()

    app.number_input(key="weight_SPY").set_value(90)
    app.button[0].click().run()

    assert not app.exception
    assert any("100" in error.value for error in app.error)
