"""Six-page Streamlit presentation for the PaySim Hadoop and Spark project."""

import html
import json
import logging
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from predictor import EXPERIMENT, LIVE_EXPERIMENT, ROOT, Predictor, inference_settings

HERE = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
NAVY = "#142640"
BLUE = "#3266bc"
TEAL = "#007b78"
MINT = "#9bd9bc"
CORAL = "#d85755"
GRID = "#e3ebf4"
MODEL_NAMES = {"lr": "Logistic Regression", "rf": "Random Forest"}

st.set_page_config(page_title="PaySim Fraud Analytics", page_icon="📊", layout="wide",
                   initial_sidebar_state="auto")
st.html(f"<style>{(HERE / 'style.css').read_text()}</style>")


@st.cache_data(show_spinner=False)
def read_table(path, revision, names=None):
    if names:
        return pd.read_csv(path, sep="\t", names=names)
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def read_json(path, revision):
    return json.loads(path.read_text())


def table(path, names=None):
    return read_table(path, path.stat().st_mtime_ns, names)


def metadata(path):
    return read_json(path, path.stat().st_mtime_ns)


def totals():
    records = table(RESULTS / "fraud_counts.txt", ("label", "count")).set_index("label")["count"]
    return int(records["Fraud"]), int(records["Legitimate"])


def type_table():
    return table(RESULTS / "fraud_by_type.tsv", ("Type", "Transactions", "Fraud", "Saved rate")).assign(
        **{"Fraud rate": lambda d: 100 * d["Fraud"] / d["Transactions"]})


def hour_table():
    return table(RESULTS / "fraud_by_time.tsv", ("Simulated hour", "Fraud")).sort_values("Simulated hour")


def amount_table():
    return table(RESULTS / "fraud_amounts.tsv", ("Type", "Fraud", "Total amount")).assign(
        **{"Average amount": lambda d: d["Total amount"] / d["Fraud"]})


def heading(section, title, description):
    st.html(f'<div class="page-heading"><div class="eyebrow">{section}</div>'
            f'<h1>{title}</h1><p>{description}</p></div>')


def flow(*nodes):
    steps = "".join(f"<li>{html.escape(node)}</li>" for node in nodes)
    st.html(f'<ol class="flow">{steps}</ol>')


def takeaway(looking, discovered, matters):
    st.markdown(f"**What are we looking at?** {looking}  \n"
                f"**What did we discover?** {discovered}  \n"
                f"**Why does it matter?** {matters}")


def plot(figure, key, height=300):
    figure.update_layout(
        height=height, margin=dict(l=12, r=16, t=19, b=12),
        paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
        font=dict(family="Arial, sans-serif", size=13, color=NAVY),
        legend=dict(orientation="h", y=-0.22),
    )
    figure.update_xaxes(showgrid=False, zeroline=False, automargin=True)
    figure.update_yaxes(gridcolor=GRID, zeroline=False, automargin=True)
    st.plotly_chart(figure, key=key, width="stretch",
                    config={"displaylogo": False, "scrollZoom": False})


def bar(data, x, y, key, color=TEAL, fmt=",.0f"):
    figure = px.bar(data, x=y, y=x, orientation="h", color_discrete_sequence=[color])
    figure.update_yaxes(autorange="reversed", title=None)
    figure.update_traces(hovertemplate=f"%{{y}}<br>%{{x:{fmt}}}<extra></extra>")
    plot(figure, key)


def overview():
    fraud, legitimate = totals()
    total = fraud + legitimate
    st.html("""
    <div class="hero">
      <div>
        <div class="eyebrow">University project · Financial analytics</div>
        <h1>Financial Fraud Detection Using Hadoop and Apache Spark</h1>
        <p>This project analyzes over 6.3 million simulated financial transactions. First, we use Hadoop MapReduce and Apache Spark to find fraud patterns and compare their results. Then, we train machine-learning models to predict potentially fraudulent transactions.</p>
      </div>
      <aside aria-label="Project stack">
        <div>Batch processing <strong>Hadoop</strong></div>
        <div>DataFrame analysis <strong>Spark</strong></div>
        <div>Fraud scoring <strong>MLlib</strong></div>
      </aside>
    </div>
    """)
    st.write("")
    columns = st.columns(4)
    for cell, (label, value) in zip(columns, (
        ("Total transactions", f"{total:,}"), ("Fraudulent transactions", f"{fraud:,}"),
        ("Legitimate transactions", f"{legitimate:,}"), ("Fraud rate", f"{fraud / total:.4%}"),
    )):
        cell.metric(label, value)
    st.write("")
    left, right = st.columns([1, 1.35])
    with left:
        with st.container(border=True):
            st.subheader("Fraudulent and legitimate transactions")
            pie = go.Figure(go.Pie(labels=["Legitimate", "Fraud"], values=[legitimate, fraud],
                                   hole=.73, sort=False, marker=dict(colors=[MINT, CORAL]),
                                   textinfo="none", hovertemplate="%{label}: %{value:,}<extra></extra>"))
            pie.add_annotation(text=f"<b>{fraud / total:.4%}</b><br>fraud", x=.5, y=.5,
                               showarrow=False, font=dict(size=21, color=NAVY))
            pie.update_layout(legend=dict(x=.5, xanchor="center"))
            plot(pie, "distribution", 250)
            st.markdown(f"**About {round(fraud / total * 10000)} in 10,000** transactions are fraudulent.")
            st.caption("Fraud is difficult to detect because most transactions are legitimate.")
    with right:
        with st.container(border=True):
            st.subheader("How the project fits together")
            flow("PaySim Dataset", "Hadoop and Spark Analysis", "Machine Learning", "Dashboard")
            st.write("Hadoop and Spark each analyze the same PaySim file. We compare their answers, "
                     "then use PaySim to train models and show the results here.")
            st.info("PaySim is simulated. The amounts have no specified currency.")
    takeaway("The project and its data.", "Fraud is rare in PaySim.", "A useful model must find fraud among many legitimate transactions.")


def analytics():
    heading("Transaction analysis", "Fraud Analytics",
            "Explore transaction volume, fraud rates, simulated amounts, and the hours with the most fraud.")
    types = type_table()
    amounts = amount_table()
    hours = hour_table()
    manifest = metadata(EXPERIMENT / "experiment.json")
    first = manifest["splits"]["train"]["first_hour"]
    last = manifest["splits"]["test"]["last_hour"]
    hours = (hours.set_index("Simulated hour").reindex(range(first, last + 1), fill_value=0)
             .rename_axis("Simulated hour").reset_index())
    selected = st.multiselect("Transaction types", types["Type"].tolist(), default=types["Type"].tolist(),
                              help="Changes the type and amount charts. The time chart always includes all types.")
    if selected:
        visible = types[types["Type"].isin(selected)]
        visible_amounts = amounts[amounts["Type"].isin(selected)]
        volume, count, rate = st.columns(3)
        for cell, title, metric, key, color, fmt in [
            (volume, "Transactions by type", "Transactions", "volume", BLUE, ",.0f"),
            (count, "Fraud by type", "Fraud", "fraud_count", CORAL, ",.0f"),
            (rate, "Fraud rate by type", "Fraud rate", "fraud_rate", TEAL, ".4f"),
        ]:
            with cell, st.container(border=True):
                st.subheader(title)
                frame = visible.rename(columns={"Fraud rate": "Fraud rate (%)"})
                bar(frame, "Type", "Fraud rate (%)" if metric == "Fraud rate" else metric, key, color, fmt)
                messages = {
                    "volume": "This shows how often each selected type occurs.",
                    "fraud_count": "In the full dataset, only CASH_OUT and TRANSFER contain fraud.",
                    "fraud_rate": "About 0.77% of transfers were fraud, compared with 0.18% of CASH_OUT. The rate is the share of each type that was fraud.",
                }
                st.caption(messages[key])
        if visible_amounts.empty:
            st.info("The selected transaction types have no recorded fraudulent amounts.")
        else:
            left, right = st.columns(2)
            for cell, label, key in [(left, "Total amount", "total_amount"),
                                      (right, "Average amount", "average_amount")]:
                with cell, st.container(border=True):
                    st.subheader(f"{label} of fraudulent transactions")
                    bar(visible_amounts, "Type", label, key, TEAL, ",.2f")
                    st.caption("Total simulated amounts involved in fraud." if key == "total_amount"
                               else "Average simulated amount per fraudulent transaction.")
    else:
        st.info("Select at least one transaction type to display the type and amount charts.")
    st.subheader("Fraud across simulated hours")
    bounds = st.slider("Simulated hour range", first, last, (first, last))
    visible_hours = hours[hours["Simulated hour"].between(*bounds)]
    peak = visible_hours.sort_values(["Fraud", "Simulated hour"], ascending=[False, True]).iloc[0]
    line = px.line(visible_hours, x="Simulated hour", y="Fraud", color_discrete_sequence=[TEAL])
    line.update_traces(fill="tozeroy", fillcolor="rgba(0,123,120,.10)")
    plot(line, "hourly_fraud", 318)
    st.caption(f'Peak in this range is {int(peak["Fraud"])} frauds at simulated hour {int(peak["Simulated hour"])}. '
               'A simulated hour is one step in PaySim, not an actual clock time.')
    top = visible_hours[visible_hours["Fraud"] > 0].sort_values(
        ["Fraud", "Simulated hour"], ascending=[False, True]).head(10)
    st.subheader("Top 10 simulated hours by fraud count")
    st.dataframe(top.rename(columns={"Fraud": "Fraud count"}).reset_index(drop=True),
                 hide_index=True, width="stretch")
    st.caption("For equal counts, the earlier hour comes first. Other tables may list tied hours in a different order.")
    takeaway("Fraud by type and simulated hour.", "The full dataset peaks at hour 212 with 40 cases.",
             "Counts show where fraud is frequent. Rates show how common fraud is within each type.")


def code_extract(path, start, stop=None):
    source = (ROOT / path).read_text()
    offset = source.index(start)
    return source[offset:source.index(stop, offset) if stop else None].strip()


def processing():
    heading("Processing the same data", "Hadoop MapReduce vs. Apache Spark",
            "We used Hadoop and Spark for the same four fraud analysis tasks. Their results matched, but they process data in different ways.")
    hadoop, spark = st.columns(2)
    with hadoop, st.container(border=True):
        st.subheader("Hadoop MapReduce")
        flow("Read from HDFS", "Mapper selects information", "Shuffle groups matching records",
             "Reducer adds counts or amounts", "Save to HDFS")
        st.caption("HDFS stores the files. Hadoop runs our Python mapper and reducer scripts.")
    with spark, st.container(border=True):
        st.subheader("Apache Spark")
        flow("Read CSV into a DataFrame", "Keep the rows we need", "Group and calculate",
             "Display the results")
        st.caption("A DataFrame is a table. Spark runs the calculations when we ask to see the results.")
    st.subheader("How we used each tool")
    comparison = pd.DataFrame([
        ("How it processes data", "Read, map, group, and reduce", "Read, filter, group, and display"),
        ("How we wrote the code", "Four pairs of Python mapper and reducer scripts", "One Python script with four exercises"),
        ("Where the input was stored", "CSV file in HDFS", "The same CSV file on the Mac"),
        ("How the results were calculated", "The reducer adds values in each group", "DataFrame operations count rows or add amounts"),
        ("Whether the results matched", "See the four checks below", "See the four checks below"),
    ], columns=["Question", "Hadoop MapReduce", "Apache Spark"])
    st.dataframe(comparison, hide_index=True, width="stretch")
    st.subheader("Do Hadoop and Spark give the same results?")
    matched = None
    try:
        evidence = metadata(HERE / "verified_artifacts.json")
        fraud, legitimate = totals()
        types, amounts, hours = type_table(), amount_table(), hour_table()
        matches = [
            evidence["counts"] == {"fraud": fraud, "legitimate": legitimate},
            evidence["by_type"] == {r["Type"]: {"total": int(r["Transactions"]), "fraud": int(r["Fraud"])}
                                    for _, r in types.iterrows()},
            evidence["amounts"] == {r["Type"]: {"count": int(r["Fraud"]), "amount": f'{r["Total amount"]:.2f}'}
                                    for _, r in amounts.iterrows()},
            evidence["by_hour"] == {str(h): n for h, n in hours.itertuples(index=False, name=None)},
        ]
        matched = all(matches)
        summaries = [
            ("Counting fraudulent transactions", f"{fraud:,} frauds and {legitimate:,} legitimate transactions"),
            ("Fraud by transaction type", f"Counts and rates for {len(types)} transaction types"),
            ("Fraudulent transaction amounts", f"Counts, totals and derived means for {len(amounts)} fraud-bearing types"),
            ("Fraud by simulated hour", f"{len(hours):,} hourly counts with {hours['Fraud'].sum():,} frauds"),
        ]
        st.dataframe(pd.DataFrame([(a, b, "Matched" if ok else "Difference found")
                                  for (a, b), ok in zip(summaries, matches)],
                                 columns=["Exercise", "Compared output", "Hadoop vs. Spark"]),
                     hide_index=True, width="stretch")
        st.caption("We checked the saved Hadoop files against a separate Spark run on the same PaySim file.")
    except FileNotFoundError:
        st.warning("The results of the Spark check are missing. See dashboard/verify_artifacts.py.")
    finding = ("Both tools gave the same answers for all four analyses." if matched
               else "Check the table and messages above for the available results.")
    takeaway("Two ways to analyze the same data.", finding,
             "Matching answers help check our results. We have not yet measured which implementation is faster.")
    st.info("Execution-time benchmark not yet measured.")
    left, right = st.columns(2)
    with left:
        st.markdown("**Hadoop example** · The mapper sends a count of 1 for each fraud and its hour.")
        st.code(code_extract("mapreduce/mapper_time.py", "for row in reader:"), language="python")
        with st.expander("Actual hourly reducer"):
            st.code(code_extract("mapreduce/reducer_time.py", "current_hour = None"), language="python")
    with right:
        st.markdown("**Spark example** · Spark keeps fraud rows, groups them by hour, and counts each group.")
        st.code(code_extract("spark/fraud_analysis.py", "fraud_by_time = (",
                             '# Number of simulated hours').split('print(')[0].strip(),
                language="python")


def latest_evaluation(pattern):
    completed = [path for path in RESULTS.glob(pattern)
                 if (path / "selection.json").is_file() and (path / "test_comparison.csv").is_file()]
    return max(completed, key=lambda path: (path / "test_comparison.csv").stat().st_mtime_ns,
               default=None)


def recall_table(rows, policy=False):
    fields = {"model": "Model", "cutoff": "Cutoff", "tp": "Fraud caught", "fn": "Fraud missed",
              "recall": "Recall", "fp": "False alerts", "precision": "Precision"}
    if policy:
        fields = {"policy": "Decision rule", **fields}
    shown = rows[list(fields)].rename(columns=fields).copy()
    for name in ("Recall", "Precision"):
        shown[name] = shown[name].map(lambda value: f"{value:.2%}")
    st.dataframe(shown, hide_index=True, width="stretch")


def recall_evaluation(folder, fresh):
    report = metadata(folder / "selection.json")
    test = report["splits"]["test"]
    rows = table(folder / "test_comparison.csv")
    st.caption(f"Test hours {test['first_hour']}–{test['last_hour']} · "
               f"{test['total']:,} transactions · {test['fraud']:,} actual frauds")
    if fresh:
        target = rows[rows["policy"] == "Recall target"].iloc[0]
        main = rows[rows["policy"].isin(["Current cutoff", "Recall target"])].sort_values("policy")
        st.write("Both forests were trained again on the same earlier hours. The model and cutoffs were chosen "
                 "on validation before the test was scored.")
    else:
        target = rows[rows["model"] == "Selected Random Forest"].iloc[0]
        main = rows
        st.write("This earlier run uses the original test window and the forest with 10× fraud weight.")
    recall_table(main, policy=fresh)
    goal = report["target_recall"]
    outcome = "met" if target["recall"] >= goal else "fell short of"
    st.info(f"The selected forest caught {target['tp']:,} frauds. Its {target['recall']:.2%} recall "
            f"{outcome} the {goal:.0%} target.")
    if fresh:
        st.subheader("Same false-alert limit")
        budget = report["validation_false_alert_limit"]
        st.write(f"We used the same limit of {budget:,} false alerts for both forests on validation. "
                 "Each cutoff was then locked. The number of alerts can change on test.")
        validation = table(folder / "validation_cutoffs.csv")
        budget_results = rows[rows["policy"] == "Same false-alert limit"]
        selected_models = budget_results["model"].tolist()
        comparable = validation[(validation["policy"] == "Same false-alert limit")
                                & validation["model"].isin(selected_models)]
        st.markdown("**Validation · same limit**")
        recall_table(comparable)
        st.markdown("**Test · locked cutoffs**")
        recall_table(budget_results)
    if folder == LIVE_EXPERIMENT:
        st.caption(f"Live Fraud Prediction uses this forest at a cutoff of {target['cutoff']:.4f}.")
    st.caption(f"Saved results: {folder.name}.")


def evaluation():
    heading("Model evaluation", "Machine Learning Comparison",
            "See how often each model caught fraud and how often it raised a false alarm.")
    final = "Original Baseline Comparison"
    legacy = "Earlier Models (Previous Experiment)"
    fresh = latest_evaluation("rf_fresh_holdout*")
    prior = latest_evaluation("rf_recall_64*")
    available = {}
    recommended = "Recommended Random Forest (Live Model)"
    published = (LIVE_EXPERIMENT / "selection.json").is_file() and (LIVE_EXPERIMENT / "test_comparison.csv").is_file()
    if published:
        available[recommended] = (LIVE_EXPERIMENT, True)
    if fresh and fresh != LIVE_EXPERIMENT:
        available["Latest Random Forest Rerun"] = (fresh, True)
    if prior:
        available["Previous Recall Tuning"] = (prior, False)
    options = [name for name in available if name != "Previous Recall Tuning"]
    options.extend([final, legacy])
    if prior:
        options.append("Previous Recall Tuning")
    view = st.radio("Evaluation", options, horizontal=True, key="evaluation_view")
    if view in available:
        recall_evaluation(*available[view])
        return
    historic = view == legacy
    filename = "original_models_audit.csv" if historic else "model_comparison.csv"
    models = table(EXPERIMENT / filename).assign(Model=lambda d: d["family"].map(MODEL_NAMES))
    if historic:
        manifest = metadata(EXPERIMENT / "original_audit.json")["split_counts"]["test"]
        models["threshold"] = 0.5
        models["pr_auc"] = models["original_style_pr_auc"]
        st.info("The earlier models used account balances and a score cutoff of 0.50. "
                "PaySim’s fraud handling can affect those balances.")
    else:
        manifest = metadata(EXPERIMENT / "experiment.json")["splits"]["test"]
        st.info("This earlier baseline comparison uses type, amount, and simulated hour. These are available before a transaction finishes. "
                "We chose each model’s cutoff before testing. The live page uses the forest from the newer recall evaluation.")
    st.caption(f"Hours {manifest['first_hour']}–{manifest['last_hour']} · "
               f"{manifest['total']:,} transactions · {manifest['fraud']:,} actual frauds")
    for cell, row in zip(st.columns(2), models.itertuples(index=False)):
        with cell, st.container(border=True):
            st.subheader(row.Model)
            st.caption("Combines input values into a score." if row.family == "lr" else "Combines the results of many decision trees.")
            st.metric("Fraud correctly detected", f"{row.tp:,} / {row.fraud:,}")
            st.write(f"Cutoff **{row.threshold:.2f}** · **{row.fp:,}** false alarms · **{row.fn:,}** fraud cases missed")
    st.subheader("Precision, recall, F1 and PR-AUC")
    labels = {"precision": "Precision", "recall": "Recall", "f1": "F1-score", "pr_auc": "PR-AUC"}
    metric_data = models[["Model", *labels]].rename(columns=labels).melt(
        id_vars="Model", var_name="Metric", value_name="Score")
    chart = px.bar(metric_data, x="Metric", y="Score", color="Model", barmode="group",
                   color_discrete_map={MODEL_NAMES["lr"]: BLUE, MODEL_NAMES["rf"]: TEAL},
                   range_y=[0, 1.09])
    chart.update_traces(hovertemplate="%{x}<br>%{y:.4f}<extra>%{fullData.name}</extra>")
    plot(chart, "model_metrics", 300)
    st.caption("The bars compare the two models on the same test. Higher values indicate better results for these four measures.")
    st.subheader("Confusion matrices")
    for cell, row in zip(st.columns(2), models.itertuples(index=False)):
        with cell, st.container(border=True):
            st.markdown(f"**{row.Model}**")
            # Scale shading to each actual class so rare-fraud errors remain visible.
            raw = [[int(row.tn), int(row.fp)], [int(row.fn), int(row.tp)]]
            normalized = [[n / sum(line) for n in line] for line in raw]
            matrix = go.Figure(go.Heatmap(
                x=["Legitimate", "Fraud"], y=["Legitimate", "Fraud"], z=normalized,
                text=[[f"{n:,}" for n in line] for line in raw], texttemplate="%{text}",
                textfont={"size": 20}, colorscale=[[0, "#edf4fa"], [1, "#81c6c8"]],
                zmin=0, zmax=1, showscale=False,
                hovertemplate="Actual: %{y}<br>Predicted: %{x}<br>Count: %{text}<br>Within actual class: %{z:.2%}<extra></extra>",
            ))
            matrix.update_xaxes(title="Predicted class", side="bottom")
            matrix.update_yaxes(title="Actual class", autorange="reversed")
            plot(matrix, f"confusion_{row.family}", 250)
    st.caption("Each row shows what really happened. Each column shows the model’s decision. The fraud row shows fraud missed and fraud correctly detected. The legitimate row shows correct clearances and false alarms.")
    st.subheader("Detected vs. missed fraud")
    outcomes = models[["Model", "tp", "fn"]].rename(columns={"tp": "Detected", "fn": "Missed"}).melt(
        id_vars="Model", var_name="Outcome", value_name="Fraud transactions")
    chart = px.bar(outcomes, y="Model", x="Fraud transactions", color="Outcome", orientation="h",
                   color_discrete_map={"Detected": TEAL, "Missed": CORAL}, barmode="stack")
    plot(chart, "fraud_outcomes", 220)
    st.caption("Each bar shows all actual fraud cases. The two colors show how many the model found and missed.")
    comparison = models[["Model", "tp", "fp", "tn", "fn", *labels,
                         "accuracy", "roc_auc", "false_positive_rate"]].rename(columns={
                             **labels, "tp": "Fraud correctly detected", "fp": "False alarms", "tn": "Legitimate correctly cleared", "fn": "Fraud missed",
                             "accuracy": "Accuracy", "roc_auc": "ROC-AUC", "false_positive_rate": "FPR"})
    formats = {name: st.column_config.NumberColumn(format="%.4f")
               for name in [*labels.values(), "Accuracy", "ROC-AUC", "FPR"]}
    st.dataframe(comparison, column_config=formats, hide_index=True, width="stretch")
    with st.expander("How to read the metrics", expanded=True):
        st.markdown(
            "- **Precision** tells us how often the model was right when it warned us about fraud.\n"
            "- **Recall** tells us how many real fraud cases the model found.\n"
            "- **F1-score** combines precision and recall in one number.\n"
            "- **PR-AUC** shows how well the model balances precision and recall across different cutoffs.\n"
            "- **Accuracy** is the share of all decisions that were correct. It can be high even if the model misses fraud.\n"
            "- **ROC-AUC** shows how well the model ranks fraud above legitimate transactions across cutoffs.\n"
            "- **False alarm rate (FPR)** is the share of legitimate transactions wrongly flagged.")
    st.caption("Compare the models within one view. The earlier and final tests used different features, time periods, and cutoffs.")
    takeaway("Two models tested on the same transactions in each view.",
             "Random Forest found more fraud and raised more false alarms in this view.",
             "The best choice depends on how much missed fraud and false alarms matter.")


@st.cache_resource(show_spinner=False)
def get_predictor():
    return Predictor(LIVE_EXPERIMENT)


def load_example(example):
    st.session_state.update(pred_step=int(example["step"]), pred_type=example["type"],
                            pred_amount=f'{example["amount"]:.2f}', prediction_result=None)


def live():
    heading("Spark MLlib inference", "Live Fraud Prediction",
            "Enter transaction details and click Predict Fraud. Our trained Random Forest model will check the transaction and estimate whether it may be fraudulent.")
    threshold, first, last = inference_settings(LIVE_EXPERIMENT)
    st.caption("Live model: Random Forest selected for the 64% recall target.")
    types = sorted(type_table()["Type"].tolist())
    form, result = st.columns([1.17, 1])
    with form, st.container(border=True):
        st.subheader("Transaction inputs")
        try:
            verified = metadata(HERE / "live_examples.json")
            if verified["threshold"] != threshold:
                raise ValueError("Demo examples belong to a different cutoff.")
            examples = verified["examples"]
            fraud_btn, legitimate_btn = st.columns(2)
            fraud_btn.button("Load Fraud Example", on_click=load_example, args=(examples["fraud"],),
                             width="stretch")
            legitimate_btn.button("Load Legitimate Example", on_click=load_example, args=(examples["legitimate"],),
                                  width="stretch")
            st.caption("Both examples are real rows from the simulated PaySim dataset. Load one, then click Predict Fraud.")
        except (FileNotFoundError, ValueError):
            st.warning("Verified demo examples are unavailable. Enter transaction details manually.")
        with st.form("transaction"):
            transaction_type = st.selectbox("Transaction type", types, key="pred_type")
            amount = st.text_input("Transaction amount", key="pred_amount", placeholder="e.g. 2500.00",
                                   help="Enter a positive number in simulated units, without currency symbols.")
            step = st.number_input("Simulated hour", min_value=first, max_value=last,
                                   step=1, key="pred_step", help=f"An hour in the PaySim simulation ({first} to {last}), not a real clock time.")
            submitted = st.form_submit_button("Predict Fraud", type="primary", width="stretch")
    if submitted:
        st.session_state.prediction_result = None
        try:
            if not amount.strip():
                raise ValueError("Enter a transaction amount.")
            value = float(amount.strip())
        except ValueError:
            st.error("Enter a valid transaction amount, for example 2500.00.")
        else:
            import math

            if not math.isfinite(value) or value <= 0:
                st.error("Enter a finite transaction amount greater than zero.")
            elif not first <= step <= last:
                st.error(f"Enter a simulated hour between {first} and {last}.")
            else:
                try:
                    with st.spinner("Scoring with the fitted Spark pipeline…"):
                        predictor = get_predictor()
                        score, alert = predictor.predict(int(step), transaction_type, value)
                    st.session_state.prediction_result = (score, alert, predictor.threshold, step, transaction_type, value)
                except (FileNotFoundError, ValueError) as error:
                    st.error(str(error))
                except Exception:
                    logging.exception("Dashboard inference failed")
                    st.error("The saved Spark pipeline could not score the transaction. "
                             "Check that Java 17 and the fitted pipeline are available, then retry.")
    with result, st.container(border=True):
        st.subheader("Model decision")
        output = st.session_state.get("prediction_result")
        if output is None:
            st.write("Submit a transaction to see its score and alert decision.")
            st.metric("Decision threshold", f"{threshold:.4f}")
        else:
            score, alert, cutoff, submitted_step, submitted_type, submitted_amount = output
            if alert:
                st.error("Potential Fraud")
            else:
                st.success("Predicted Legitimate")
            score_cell, cutoff_cell = st.columns(2)
            score_cell.metric("Model score", f"{score:.4f}")
            cutoff_cell.metric("Applied threshold", f"{cutoff:.4f}")
            st.write("The score reached the cutoff and triggered an alert." if alert
                     else "The score was below the cutoff, so the model did not trigger an alert.")
            st.caption(f"Scored transaction · {submitted_type} · amount {submitted_amount:,.2f} · hour {submitted_step}")
        st.caption("The decision threshold is a cutoff. If the score reaches it, the model flags the transaction for review.")
        st.warning("This experimental model was trained on simulated data. Read the score as a model output, not a real-world chance of fraud.")
    takeaway("A live check of one transaction.", "The model uses only type, amount, and simulated hour.",
             "An alert tells us what to review. A model can still make mistakes.")


def methodology():
    heading("How we did the project", "Project Methodology",
            "Follow the project from one PaySim file to a working fraud demo.")
    items = [
        ("Collect the Data", "Start with PaySim, a file of simulated mobile-money transactions."),
        ("Analyze with Hadoop", "Use Python map and reduce scripts to count transactions and add amounts."),
        ("Analyze with Spark", "Repeat the four tasks using Spark tables called DataFrames."),
        ("Compare the Results", "Check each Spark result against the saved Hadoop result."),
        ("Train Machine-Learning Models", "Learn from early hours, choose settings on later hours, and test on the last hours."),
        ("Predict Fraud and Visualize Results", "Show the findings and let people try the trained Random Forest."),
    ]
    for index in range(0, len(items), 2):
        for cell, (label, copy) in zip(st.columns(2), items[index:index + 2]):
            with cell, st.container(border=True):
                st.subheader(label)
                st.write(copy)
    st.markdown("**Limits** · PaySim uses simulated data. Fraud is rare. The models can miss fraud or flag legitimate transactions. "
                "We have not yet measured execution times.")
    with st.expander("Technical setup and test hours"):
        st.markdown("**Hadoop** · Version 3.2.1 in Docker Compose. HDFS stores the files, YARN schedules jobs, and the NodeManager runs the Python Streaming tasks.\n\n"
                    "**Spark** · PySpark 3.5.10 with Java 17. It ran on the Mac in local mode with two threads.\n\n"
                    "**Final models** · Train on hours 1–520, choose settings on hours 521–631, and test on hours 632–743. We kept every row in the last two periods.")
    takeaway("Six steps from data to demo.", "We could check the same results with two tools and test models on later hours.",
             "The order makes it clear which data each tool and model used.")
    st.markdown("**Sources** · [PaySim dataset and author notes](https://www.kaggle.com/ealaxi/paysim1/metadata) · "
                "[Hadoop MapReduce tutorial](https://hadoop.apache.org/docs/r3.2.1/hadoop-mapreduce-client/hadoop-mapreduce-client-core/MapReduceTutorial.html) · "
                "[Spark ML pipelines](https://spark.apache.org/docs/3.5.10/api/scala/org/apache/spark/ml/PipelineModel.html)")


PAGES = {
    "Executive Overview": overview,
    "Fraud Analytics": analytics,
    "Hadoop vs. Spark": processing,
    "Machine Learning Comparison": evaluation,
    "Live Fraud Prediction": live,
    "Project Methodology": methodology,
}
with st.sidebar:
    st.html('<div class="side-brand"><div class="side-mark" aria-hidden="true">P</div>'
            '<div><strong>PaySim Analytics</strong><small>University project</small></div></div>')
    page = st.radio("Dashboard navigation", list(PAGES), label_visibility="collapsed")
    st.divider()
    st.caption("Hadoop MapReduce · Apache Spark · MLlib")
try:
    PAGES[page]()
except FileNotFoundError as exc:
    path = Path(exc.filename).name if exc.filename else str(exc)
    st.error(f"A required project file is missing ({path}). Restore the saved artifact and reload this page.")
except (KeyError, ValueError, pd.errors.ParserError):
    logging.exception("Dashboard artifact could not be read")
    st.error("A saved result has an unexpected format. Check the project's results files and reload this page.")
