"""Interactive views for held-out errors, feature shifts and model experiments."""
import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from prepare_data import FEATURES, GASES
from run_experiments import OUTPUT
from train import DEV, TEST, regression_metrics

BATCH_COLORS = ["#39EAD2", "#FFAE52"]
CONCENTRATION_BINS = [0, 10, 25, 50, 100, 200, 400, 800, float("inf")]


@st.cache_data
def load_experiments(revision):
    return joblib.load(OUTPUT)


def error_breakdown(predictions):
    estimates = predictions.assign(
        Gas=predictions.gas_id.map(GASES),
        Batch=predictions.batch.map(lambda batch: f"Batch {batch}"),
        Bias=predictions.estimated_concentration_ppmv - predictions.concentration_ppmv,
    )
    for panel, (batch, rows) in zip(st.columns(2), estimates.groupby("Batch", sort=False)):
        with panel.container(border=True):
            st.subheader(batch)
            count, error = st.columns(2)
            count.metric("Readings", f"{len(rows):,}")
            error.metric("MAE", f"{rows.absolute_error_ppmv.mean():,.2f} ppmv")
            summary = rows.groupby("Gas").agg(
                Samples=("gas_id", "size"), Minimum=("concentration_ppmv", "min"),
                Maximum=("concentration_ppmv", "max"), MAE=("absolute_error_ppmv", "mean"),
                Bias=("Bias", "mean"),
            ).reindex(GASES.values())
            summary["Samples"] = summary.Samples.fillna(0).astype(int)
            summary.insert(1, "Gas mix (%)", 100 * summary.Samples / len(rows))
            summary.columns = ["Samples", "Gas mix (%)", "Min (ppmv)", "Max (ppmv)",
                               "MAE (ppmv)", "Bias (ppmv)"]
            st.dataframe(summary.round(2), width="stretch")
    st.subheader("Actual vs. predicted concentration")
    st.caption("The dashed line marks a perfect prediction (y = x). Points above it are "
               "overestimates and points below it are underestimates.")
    gas = st.selectbox("Gas shown", ["All gases", *GASES.values()])
    points = estimates if gas == "All gases" else estimates[estimates.Gas == gas]
    low = min(0.0, points.estimated_concentration_ppmv.min())
    high = max(points.concentration_ppmv.max(), points.estimated_concentration_ppmv.max())
    scale = alt.Scale(domain=[low, high])
    line = alt.Chart(pd.DataFrame({"actual": [low, high], "predicted": [low, high]})).mark_line(
        color="#D0C7FF", strokeDash=[5, 5]).encode(
        x=alt.X("actual:Q", title="Actual (ppmv)", scale=scale),
        y=alt.Y("predicted:Q", title="Predicted (ppmv)", scale=scale),
    )
    scatter = alt.Chart(points).mark_circle(size=30, opacity=0.48).encode(
        x=alt.X("concentration_ppmv:Q", title="Actual (ppmv)", scale=scale),
        y=alt.Y("estimated_concentration_ppmv:Q", title="Predicted (ppmv)", scale=scale),
        color=alt.Color("Batch:N", scale=alt.Scale(
            domain=[f"Batch {batch}" for batch in TEST], range=BATCH_COLORS),
            legend=alt.Legend(orient="top", title=None, symbolOpacity=1)),
        tooltip=["Batch:N", "Gas:N",
                 alt.Tooltip("concentration_ppmv:Q", title="Actual (ppmv)", format=".2f"),
                 alt.Tooltip("estimated_concentration_ppmv:Q", title="Predicted (ppmv)", format=".2f"),
                 alt.Tooltip("Bias:Q", title="Bias (ppmv)", format="+.2f")],
    )
    st.altair_chart((line + scatter).properties(height=385), width="stretch")
    st.caption("SVR predictions · Bias = predicted concentration − actual concentration.")


def matched_groups(reference, evaluation, gas):
    """Give each shared concentration band equal weight on both sides."""
    sides = []
    for rows in (reference, evaluation):
        selected = rows[rows.gas_id == gas]
        bands = pd.cut(selected.concentration_ppmv, CONCENTRATION_BINS, right=False)
        sides.append(dict(iter(selected.groupby(bands, observed=True))))
    shared = [band for band in sides[0] if all(len(side.get(band, ())) >= 5 for side in sides)]
    if not shared:
        return None
    samples = [pd.concat([side[band] for band in shared]) for side in sides]
    weights = [np.concatenate([np.full(len(side[band]), 1 / (len(shared) * len(side[band])))
                               for band in shared]) for side in sides]
    return samples, weights, shared


def feature_shift(readings):
    left, right = st.columns(2)
    batch = left.selectbox("Compare against training batches 1–8", TEST, index=1)
    gas = right.selectbox("Match by gas and concentration", ["All readings", *GASES.values()])
    groups = [readings[readings.batch.isin(DEV)], readings[readings.batch == batch]]
    weights = [np.full(len(rows), 1 / len(rows)) for rows in groups]
    if gas != "All readings":
        gas_id = next(key for key, value in GASES.items() if value == gas)
        matched = matched_groups(*groups, gas_id)
        if matched is None:
            st.info("No shared concentration band has at least five readings on both sides.")
            return
        groups, weights, bands = matched
        st.caption("Shared bands in ppmv with at least five readings per side. Each band gets equal "
                   "weight in both groups. " + ", ".join(str(band) for band in bands))
    names = ["Training batches 1–8", f"Batch {batch}"]
    st.caption(f"{names[0]}: {len(groups[0]):,} readings · {names[1]}: {len(groups[1]):,} readings")
    arrays = [rows[FEATURES].to_numpy() for rows in groups]
    means = [np.average(values, weights=w, axis=0) for values, w in zip(arrays, weights)]
    spread = np.sqrt(np.average((arrays[0] - means[0]) ** 2, weights=weights[0], axis=0))
    shift = np.divide(means[1] - means[0], spread, out=np.full(len(FEATURES), np.nan),
                      where=spread > 0)
    ranking = pd.DataFrame({"Feature": FEATURES, "Mean shift (training SD)": shift,
                            "Absolute shift": np.abs(shift)}).sort_values(
                                "Absolute shift", ascending=False, ignore_index=True)
    table, chart = st.columns([1, 2], gap="medium")
    with table.container(border=True):
        st.subheader("Feature shift ranking")
        st.dataframe(ranking.round(3), hide_index=True, width="stretch")
    with chart.container(border=True):
        feature = st.selectbox("Inspect feature distribution", ranking.Feature.tolist(),
                               key=f"feature_{batch}_{gas}")
        index = FEATURES.index(feature)
        edges = np.histogram_bin_edges(np.concatenate([a[:, index] for a in arrays]), bins=40)
        histograms = []
        for values, weight, name in zip(arrays, weights, names):
            density, _ = np.histogram(values[:, index], bins=edges, weights=weight)
            histograms.append(pd.DataFrame({"Left": edges[:-1], "Right": edges[1:],
                                            "Share": density, "Group": name}))
        chart = alt.Chart(pd.concat(histograms)).mark_bar(opacity=0.47).encode(
            x=alt.X("Left:Q", title=feature), x2="Right:Q",
            y=alt.Y("Share:Q", stack=None, axis=alt.Axis(format="%"), title="Share of readings"),
            color=alt.Color("Group:N", scale=alt.Scale(domain=names, range=BATCH_COLORS)),
            tooltip=["Group:N", "Left:Q", "Right:Q", alt.Tooltip("Share:Q", format=".1%")],
        ).properties(height=300)
        st.altair_chart(chart, width="stretch")
    st.caption("Shift is the difference between group means divided by the training-group standard "
               "deviation. Concentration-band matching can reduce composition effects. "
               "Differences within bands and other conditions can still affect the comparison.")


def recalibration(results):
    st.subheader("Retrospective Batch 10 recalibration")
    st.caption("Batch 10 was examined before this experiment. Each updated model is refitted on "
               "batches 1–8 plus a fixed, nested sample of labeled Batch 9 readings. Every option "
               "is scored on the same Batch 10 readings. The 0% row is the frozen baseline.")
    by_fraction = {row["Batch 9 used (%)"]: row for row in results}
    fraction = st.segmented_control(
        "Labeled Batch 9 readings used for adaptation", list(by_fraction), default=0,
        required=True, wrap=True,
        format_func=lambda value: f"{value}% ({by_fraction[value]['Adaptation readings']})",
    )
    selected, frozen = by_fraction[fraction], by_fraction[0]
    for panel, (name, row) in zip(st.columns(2), [("Frozen models", frozen),
                                                  ("Selected adaptation", selected)]):
        with panel.container(border=True):
            st.subheader(name)
            gas, concentration = st.columns(2)
            gas.metric("Batch 10 macro F1", f"{row['Macro F1']:.3f}")
            concentration.metric("Batch 10 MAE", f"{row['MAE (ppmv)']:.2f} ppmv")
    st.dataframe(pd.DataFrame(results).round(4), hide_index=True, width="stretch")


def routing_comparison(predictions, routes):
    st.caption("Six gas-specific SVRs are trained on batches 1–8. Prediction-time routing uses "
               "the frozen classifier's gas prediction. Actual-gas routing uses the answer label "
               "to diagnose routing error. All results are retrospective.")
    rows = []
    for label, mask in [("Combined", predictions.batch.isin(TEST)),
                        *[(f"Batch {batch}", predictions.batch == batch) for batch in TEST]]:
        for method, values in routes.items():
            metrics = regression_metrics(predictions.loc[mask, "concentration_ppmv"], values[mask])
            rows.append({"Evaluation": label, "Method": method, "Readings": int(mask.sum()),
                         "MAE (ppmv)": metrics["mae_ppmv"], "RMSE (ppmv)": metrics["rmse_ppmv"]})
    scores = pd.DataFrame(rows)
    tables = st.tabs(["Combined", *[f"Batch {batch}" for batch in TEST]])
    for tab, (label, block) in zip(tables, scores.groupby("Evaluation", sort=False)):
        tab.dataframe(block.drop(columns="Evaluation").round(2), hide_index=True, width="stretch")
    st.caption("The MAE gap between the two routing methods shows the observed impact of "
               "classification-based routing on these same readings.")


def cluster_explorer(coordinates, alignment):
    controls, plot = st.columns([1, 2], gap="medium")
    with controls.container(border=True):
        mode = st.segmented_control("Color points by", ["Cluster", "Actual gas", "Batch"],
                                    default="Cluster", required=True, wrap=True)
        st.write("Six K-means clusters fitted on scaled batches 1–8. Later readings are "
                 "assigned to the fitted centroids.")
        st.dataframe(pd.DataFrame.from_dict(alignment, orient="index").round(3), width="stretch")
        st.caption("Adjusted Rand index (ARI) measures agreement above chance. Higher values "
                   "indicate stronger alignment. Gas and batch membership can be related.")
    with plot.container(border=True):
        field = {"Cluster": "cluster", "Actual gas": "gas", "Batch": "batch"}[mode]
        scatter = alt.Chart(coordinates).mark_circle(size=24, opacity=0.45, clip=True).encode(
            x=alt.X("pc1:Q", title="PC1"), y=alt.Y("pc2:Q", title="PC2"),
            color=alt.Color(f"{field}:N", title=mode),
            tooltip=["cluster:N", "gas:N", "batch:N", "pc1:Q", "pc2:Q"],
        ).properties(height=410).interactive()
        with alt.data_transformers.enable("default", max_rows=None):
            st.altair_chart(scatter, width="stretch")
        st.caption("Uses the same training-fitted PCA projection as Batch Performance.")


def analysis_page():
    st.header(":orange[:material/science:] Drift Lab", anchor=False)
    if not OUTPUT.is_file():
        st.info("Generate the analysis results from the project folder.")
        st.code(r".\.venv\Scripts\python.exe run_experiments.py", language="powershell")
        return
    data = load_experiments(OUTPUT.stat().st_mtime_ns)
    view = st.segmented_control(
        "Analysis", ["Error Breakdown", "Sensor Feature Shift", "Recalibration",
                     "Gas-Aware Estimation", "K-means Explorer"],
        default="Error Breakdown", required=True, wrap=True,
    )
    if view == "Error Breakdown":
        error_breakdown(data["predictions"])
    elif view == "Sensor Feature Shift":
        feature_shift(data["readings"])
    elif view == "Recalibration":
        recalibration(data["recalibration"])
    elif view == "Gas-Aware Estimation":
        routing_comparison(data["predictions"], data["routes"])
    else:
        cluster_explorer(data["clusters"], data["alignment"])
