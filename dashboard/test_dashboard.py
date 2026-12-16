"""Run with .venv/bin/python dashboard/test_dashboard.py from the project root."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

HERE = Path(__file__).resolve().parent
app = AppTest.from_file(str(HERE / "app.py"), default_timeout=90).run()


def button(label):
    return next(item for item in app.button if item.label == label)


def navigate(name):
    app.sidebar.radio[0].set_value(name).run()
    assert not app.exception and not app.error, (name, app.exception, app.error)


assert [metric.value for metric in app.metric] == ["6,362,620", "8,213", "6,354,407", "0.1291%"]
assert len(app.get("plotly_chart")) == 1

navigate("Fraud Analytics")
assert len(app.get("plotly_chart")) == 6
assert app.dataframe[0].value.iloc[0].tolist() == [212, 40]
app.multiselect[0].set_value(["PAYMENT"]).run()
assert any("no recorded fraudulent amounts" in msg.value for msg in app.info)
app.slider[0].set_value((210, 213)).run()
assert app.dataframe[0].value.iloc[0].tolist() == [212, 40]

navigate("Hadoop vs. Spark")
assert app.dataframe[1].value["Hadoop vs. Spark"].tolist() == ["Matched"] * 4
assert any("not yet measured" in msg.value for msg in app.info)
assert len(app.code) == 3

navigate("Machine Learning Comparison")
view = app.radio(key="evaluation_view")
if "Recommended Random Forest (Live Model)" in view.options:
    assert view.value == "Recommended Random Forest (Live Model)"
    assert len(app.dataframe) == 3
    assert {"Fraud caught", "Fraud missed", "Recall", "False alerts", "Precision"} <= set(app.dataframe[0].value)
    assert len(app.dataframe[2].value) == 2
    assert app.dataframe[0].value["Fraud caught"].tolist() == [841, 871]
if "Previous Recall Tuning" in view.options:
    app.radio(key="evaluation_view").set_value("Previous Recall Tuning").run()
    assert 759 in app.dataframe[0].value["Fraud caught"].tolist()
app.radio(key="evaluation_view").set_value("Original Baseline Comparison").run()
assert [metric.value for metric in app.metric] == ["290 / 1,252", "481 / 1,252"]
assert len(app.get("plotly_chart")) == 4
app.radio(key="evaluation_view").set_value("Earlier Models (Previous Experiment)").run()
assert [metric.value for metric in app.metric] == ["116 / 1,654", "916 / 1,654"]
assert app.dataframe[0].value["False alarms"].tolist() == [0, 50]

navigate("Project Methodology")
assert len(app.subheader) == 6

navigate("Live Fraud Prediction")
button("Load Fraud Example").click().run()
assert (app.selectbox[0].value, app.number_input[0].value, app.text_input[0].value) == (
    "CASH_OUT", 401, "1672570.76")
button("Predict Fraud").click().run()
assert not app.exception and [msg.value for msg in app.error] == ["Potential Fraud"]
assert [metric.value for metric in app.metric] == ["0.8983", "0.4463"]
button("Load Legitimate Example").click().run()
assert (app.selectbox[0].value, app.number_input[0].value, app.text_input[0].value) == (
    "CASH_IN", 401, "1451.49")
button("Predict Fraud").click().run()
assert not app.exception and app.success[0].value == "Predicted Legitimate"
assert [metric.value for metric in app.metric] == ["0.0183", "0.4463"]

# A manually entered transaction, plus missing, malformed and nonfinite inputs.
app.selectbox[0].set_value("PAYMENT")
app.number_input[0].set_value(250)
app.text_input[0].set_value("1234.56")
button("Predict Fraud").click().run()
assert not app.exception and [m.label for m in app.metric] == ["Model score", "Applied threshold"]
for invalid in ("", "abc", "NaN", "-25"):
    app.text_input[0].set_value(invalid)
    button("Predict Fraud").click().run()
    assert not app.exception and app.error and not app.success
    assert all(m.label != "Model score" for m in app.metric)

with TemporaryDirectory() as missing, patch("predictor.ROOT", Path(missing)):
    missing_app = AppTest.from_file(str(HERE / "app.py"), default_timeout=90).run()
    assert not missing_app.exception
    assert any("fraud_counts.txt" in msg.value for msg in missing_app.error)

from predictor import Predictor

with TemporaryDirectory() as missing:
    from predictor import EXPERIMENT

    (Path(missing) / "experiment.json").write_text((EXPERIMENT / "experiment.json").read_text())
    try:
        Predictor(missing)
    except FileNotFoundError as exc:
        assert "pipeline_rf" in str(exc)
    else:
        raise AssertionError("Missing pipeline must be reported.")

print("PASS: six pages, aggregates, filters, both ML views, live examples, manual and invalid inputs, missing artifacts.")
