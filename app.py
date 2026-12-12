"""Streamlit demo for the saved sensor drift experiment."""
import json
from pathlib import Path

import altair as alt
import joblib
import pandas as pd
import streamlit as st

from analysis_ui import analysis_page
from prepare_data import ARTIFACTS, FEATURES, GASES

ARTIFACT_FILES = ("metrics.json", "audit.json", "classifier.joblib", "regressor.joblib",
                  "test_readings.csv.gz", "pca_coordinates.csv")

st.set_page_config(page_title="Gas Sensor Drift Monitor", page_icon=":material/sensors:", layout="wide")

@st.cache_resource
def load_models(revisions):
    return tuple(joblib.load(ARTIFACTS / name) for name in ARTIFACT_FILES[2:4])


@st.cache_data
def load_tables(revisions):
    report, audit = [json.loads((ARTIFACTS / name).read_text(encoding="utf-8"))
                     for name in ARTIFACT_FILES[:2]]
    return (report, audit, pd.read_csv(ARTIFACTS / ARTIFACT_FILES[4]),
            pd.read_csv(ARTIFACTS / ARTIFACT_FILES[5]))


def predict_reading(report, readings, models):
    st.caption("Select a test reading to identify the gas and estimate its concentration. Reveal the measured values to check the prediction.")
    controls, results = st.columns([1, 2], gap="medium")
    with controls.container(border=True, key="reading"):
        st.subheader(":violet[:material/tune:] Test reading", anchor=False)
        batch = st.selectbox("Held-out batch", report["test_batches"])
        batch_rows = readings[readings.batch == batch].set_index("source_row")
        sample = st.selectbox("Sample number", batch_rows.index.tolist(),
                              help="Line number in the original batch file.")
        reveal = st.checkbox("Reveal actual values")
    row = batch_rows.loc[sample]
    sensor = batch_rows.loc[[sample], FEATURES]
    classifier, regressor = models
    gas = GASES[int(classifier.predict(sensor)[0])]
    concentration = float(regressor.predict(sensor)[0])
    with results.container(border=True, key="prediction"):
        st.subheader(":green[:material/auto_graph:] Model prediction", anchor=False)
        left, right = st.columns(2)
        left.metric("Predicted gas", gas)
        right.metric("Estimated concentration", f"{concentration:,.2f} ppmv")
        left.caption(f":green-badge[{report['selected_classifier']}] Gas classification")
        right.caption(f":red-badge[{report['selected_regressor']}] Parts per million by volume")
        if reveal:
            st.divider()
            actual, measured, error = st.columns(3)
            actual.metric("Actual gas", GASES[int(row.gas_id)])
            measured.metric("Actual concentration", f"{row.concentration_ppmv:,.2f} ppmv")
            error.metric("Absolute concentration error",
                         f"{abs(concentration - row.concentration_ppmv):,.2f} ppmv")


    with st.container(border=True, key="profile"):
        st.subheader(":orange[:material/equalizer:] Sensor feature profile", anchor=False)
        st.caption(f"Each bar shows how far a feature is above or below the batch {batch} "
                   "average, in standard deviations. Features with no variation are omitted.")
        values = batch_rows[FEATURES]
        spread = values.std()
        scores = (values.loc[sample] - values.mean()) / spread.where(spread > 0)
        profile = pd.DataFrame({"Feature": range(1, len(FEATURES) + 1),
                                "Deviation": scores.to_numpy(),
                                "Value": values.loc[sample].to_numpy()}).dropna()
        bars = alt.Chart(profile).mark_bar().encode(
            x=alt.X("Feature:O", axis=alt.Axis(values=list(range(8, 129, 8)), labelAngle=0)),
            y=alt.Y("Deviation:Q", title="Standard deviations"),
            color=alt.condition("datum.Deviation >= 0", alt.value("#39EAD2"), alt.value("#FF79BB")),
            tooltip=["Feature:O", alt.Tooltip("Value:Q", format=".4g"),
                     alt.Tooltip("Deviation:Q", format="+.2f")],
        ).properties(height=175)
        st.altair_chart(bars, width="stretch")


def format_r2(value):
    return "Undefined" if value is None else f"{value:.3f}"


def batch_performance(report, audit, coordinates):
    st.header(":blue[:material/bar_chart:] Batch Performance", anchor=False)
    st.caption("Final test · trained on batches 1–8 and evaluated on batches 9–10")
    final = report["final_test"]
    performance = []
    for label, block in final.items():
        reg = block["regression"]
        performance.append({"Test batch": label, "Samples": block["samples"],
                            "Macro F1": round(block["classification"]["macro_f1"], 4),
                            "MAE (ppmv)": round(reg["mae_ppmv"], 2),
                            "RMSE (ppmv)": round(reg["rmse_ppmv"], 2),
                            "R²": format_r2(reg["r2"]), "Gases present": sum(
                                count > 0 for count in block["gas_coverage"].values())})
    scores = pd.DataFrame(performance)
    batches = scores[scores["Test batch"] != "Combined"]
    for panel, metric, title, color in zip(
        st.columns(2), ("Macro F1", "MAE (ppmv)"),
        ("Gas classification", "Concentration error"), ("#FF79BB", "#39EAD2"),
    ):
        with panel.container(border=True):
            st.subheader(title)
            axis = alt.Scale(domain=[0, 1]) if metric == "Macro F1" else alt.Scale(zero=True)
            bars = alt.Chart(batches).mark_bar(color=color, cornerRadiusEnd=5).encode(
                x=alt.X("Test batch:N", title="Batch"),
                y=alt.Y(field=metric, type="quantitative", scale=axis),
                tooltip=["Test batch:N", alt.Tooltip(field=metric, type="quantitative"),
                         "Samples:Q"],
            ).properties(height=155)
            st.altair_chart(bars, width="stretch")
    st.caption("Batch composition, including gas proportions and concentration ranges, can affect "
               "scores. PCA shows observed feature shifts across batches.")
    coverage = pd.DataFrame(audit["coverage"])
    coverage = coverage[coverage.batch.isin(report["test_batches"])]
    with st.expander("Batch scores and gas coverage"):
        st.dataframe(scores, hide_index=True, width="stretch")
        st.dataframe(coverage.rename(columns={
            "batch": "Batch", "gas": "Gas", "count": "Samples",
            "min_ppmv": "Min (ppmv)", "max_ppmv": "Max (ppmv)",
        }), hide_index=True, width="stretch")
    left, right = st.columns(2)
    with left.container(border=True):
        st.subheader("Confusion matrix")
        selection = st.selectbox("Test block", list(final))
        classification = final[selection]["classification"]
        labels = list(GASES.values())
        counts = pd.DataFrame(classification["confusion_matrix"], index=labels, columns=labels)
        cells = counts.rename_axis("Actual").reset_index().melt("Actual", var_name="Predicted",
                                                                value_name="Samples")
        heatmap = alt.Chart(cells).encode(x=alt.X("Predicted:N", sort=labels),
                                        y=alt.Y("Actual:N", sort=labels))
        tiles = heatmap.mark_rect(stroke="#383E5B", strokeWidth=0.5).encode(
            color=alt.Color("Samples:Q", scale=alt.Scale(
                domain=[0, int(cells.Samples.max())], range=["#1C2037", "#39EAD2"])),
            tooltip=list(cells),
        )
        annotations = heatmap.mark_text(fontWeight="bold").encode(
            text="Samples:Q", color=alt.condition(
                alt.datum.Samples > 0.45 * cells.Samples.max(),
                alt.value("#0E1020"), alt.value("#F1F3FF")),
        )
        st.altair_chart((tiles + annotations).properties(height=320), width="stretch")
        per_class = pd.DataFrame(classification["per_class"]).loc[
            ["precision", "recall", "support"], labels].T
        st.dataframe(per_class.rename_axis("Gas").round(3), width="stretch")
        st.caption(report["label_policy"])
    with right.container(border=True):
        st.subheader("2D PCA by batch")
        variance = report["pca_variance_ratio"]
        scatter = alt.Chart(coordinates).mark_circle(clip=True).encode(
            x=alt.X("pc1:Q", title=f"PC1 ({variance[0]:.1%} of development variance)"),
            y=alt.Y("pc2:Q", title=f"PC2 ({variance[1]:.1%} of development variance)"),
            color=alt.Color("batch:N", title="Batch", sort=list(range(1, 11))),
            size=alt.condition(alt.datum.batch >= 9, alt.value(35), alt.value(18)),
            opacity=alt.condition(alt.datum.batch >= 9, alt.value(0.7), alt.value(0.28)),
            tooltip=["batch:N", "pc1:Q", "pc2:Q"],
        ).properties(height=380).interactive()
        with alt.data_transformers.enable("default", max_rows=None):
            st.altair_chart(scatter, width="stretch")
        st.caption("Scaler and PCA fitted on batches 1–8. Batches 9–10 use that same projection.")


def score_table(results, metric, winner):
    rows = []
    for name, result in results.items():
        rows.append({"Model": name, "Selected": name == winner,
                     f"Mean {metric}": round(result["mean_score"], 4),
                     **{f"Batch {fold['validation_batch']}": round(fold[metric], 4)
                        for fold in result["folds"]}})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


def comparison(report):
    st.header(":red[:material/compare_arrows:] Model Comparison", anchor=False)
    st.caption("Development validation · each fold trains on earlier batches and validates on "
               "one later batch. Each fold has equal weight.")
    classification, regression = st.columns(2)
    with classification.container(border=True):
        st.metric("Selected gas classifier", report["selected_classifier"])
    with regression.container(border=True):
        st.metric("Selected concentration model", report["selected_regressor"])
    gas_tab, concentration_tab = st.tabs(["Gas classification", "Concentration regression"])
    with gas_tab:
        st.subheader("Validation macro F1")
        score_table(report["validation_classification"], "macro_f1", report["selected_classifier"])
        st.caption("Higher is better. Compare logistic regression and SVM with and without "
                   "32-component PCA. Gaussian Naive Bayes treats sensor features as "
                   "independent within each gas class. Dummy baselines cannot win selection.")
        if "knn_search" in report:
            search = report["knn_search"]
            k = search["best_k"]
            st.subheader(f"Choosing K for scaled KNN · K = {k}")
            st.caption("The highest mean macro F1 across six development folds wins. "
                       "Ties favor smaller K. The unscaled model uses the same K for comparison.")
            scores = pd.DataFrame(search["scores"])
            curve = alt.Chart(scores).encode(
                x=alt.X("k:Q", title="Neighbors (K)", axis=alt.Axis(values=scores.k.tolist())),
                y=alt.Y("mean_macro_f1:Q", title="Mean macro F1", scale=alt.Scale(zero=False)),
                tooltip=[alt.Tooltip("k:Q", title="K"),
                         alt.Tooltip("mean_macro_f1:Q", title="Mean macro F1", format=".4f")])
            line = curve.mark_line(color="#39EAD2", point=True)
            best = curve.transform_filter(alt.datum.k == k).mark_circle(size=160, color="#FFAE52")
            st.altair_chart((line + best).properties(height=210), width="stretch")
    with concentration_tab:
        st.subheader("Validation MAE (ppmv)")
        score_table(report["validation_regression"], "mae_ppmv", report["selected_regressor"])
        st.caption("Lower is better. Polynomial regression uses 16 principal components "
                   "and their squares and pairwise interactions. Ridge regularization "
                   "limits overfitting. The median baseline is for comparison only.")
    with st.expander("Fold setup and detailed validation metrics"):
        for fold in report["folds"]:
            missing = ", ".join(fold["missing_validation_gases"]) or "None"
            st.write(f"Train {fold['train_batches']} → validate batch "
                     f"{fold['validation_batch']} · Absent gases: {missing}")
        st.caption(report["label_policy"])
        st.download_button("Download validation metrics and splits", json.dumps({
            key: report[key] for key in ("folds", "label_policy", "selection_policy", "knn_search",
                                         "validation_classification", "validation_regression")
            if key in report
        }, indent=2), "validation.json", "application/json")
    st.info("See Batch Performance for the final held-out results.")


def main():
    st.html(Path(__file__).with_name("theme.html"))
    st.title(":material/sensors: Gas Sensor Drift Monitor", anchor=False)
    missing = [name for name in ARTIFACT_FILES if not (ARTIFACTS / name).is_file()]
    if missing:
        st.error(f"Missing files in artifacts/: {', '.join(missing)}")
        st.code(".\\.venv\\Scripts\\python.exe prepare_data.py\n"
                ".\\.venv\\Scripts\\python.exe train.py", language="powershell")
        st.stop()
    revisions = tuple((ARTIFACTS / name).stat().st_mtime_ns for name in ARTIFACT_FILES)
    report, audit, readings, coordinates = load_tables(revisions)
    page = st.segmented_control(
        "Screen", ["Predict a Reading", "Batch Performance", "Model Comparison", "Drift Lab"],
        default="Predict a Reading", key="navigation", required=True, wrap=True, width="stretch", label_visibility="collapsed",
    )
    if page == "Predict a Reading":
        predict_reading(report, readings, load_models(revisions))
    elif page == "Batch Performance":
        batch_performance(report, audit, coordinates)
    elif page == "Drift Lab":
        analysis_page()
    else:
        comparison(report)


if __name__ == "__main__":
    main()

