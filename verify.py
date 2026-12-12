"""Check real source rows, saved predictions and the three Streamlit screens."""
import json
from itertools import islice

import joblib
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from prepare_data import ARTIFACTS, FEATURES, GASES, RAW, ROOT, parse_row


def main():
    with (RAW / "batch1.dat").open() as source:
        first = next(source)
    gas, ppmv, features = parse_row(first)
    assert (GASES[gas], ppmv, features[0], features[-1]) == (
        "Ethanol", 10.0, 15596.1621, -2.654529)
    target, *tokens = first.split()
    assert parse_row(" ".join([target, *reversed(tokens)])) == (gas, ppmv, features)
    for invalid in (tokens[:-1], [*tokens[:-1], tokens[0]], [*tokens[:-1], "128:nan"]):
        try:
            parse_row(" ".join([target, *invalid]))
        except ValueError:
            continue
        raise AssertionError("Parser accepted malformed feature indices or values")

    metrics = json.loads((ARTIFACTS / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["development_batches"] == list(range(1, 9))
    assert metrics["test_batches"] == [9, 10]
    search = metrics["knn_search"]
    scores = search["scores"]
    for row in scores:
        assert len(row["fold_macro_f1"]) == len(metrics["folds"])
        np.testing.assert_allclose(np.mean(row["fold_macro_f1"]), row["mean_macro_f1"])
    best = max(scores, key=lambda row: (row["mean_macro_f1"], -row["k"]))
    assert search["best_k"] == best["k"]
    classification = metrics["validation_classification"]
    regression = metrics["validation_regression"]
    np.testing.assert_allclose(classification["KNN (scaled)"]["mean_score"], best["mean_macro_f1"])
    for result in [classification["Logistic regression + PCA"],
                   classification["Gaussian Naive Bayes"],
                   regression["Polynomial regression (degree 2)"]]:
        assert np.isfinite(result["mean_score"])
        assert [f["validation_batch"] for f in result["folds"]] == list(range(3, 9))
    for fold in metrics["folds"]:
        valid = fold["validation_batch"]
        assert fold["train_batches"] == list(range(1, valid))
        assert valid in metrics["development_batches"]
    classifier = joblib.load(ARTIFACTS / "classifier.joblib")
    regressor = joblib.load(ARTIFACTS / "regressor.joblib")
    assert list(classifier.feature_names_in_) == list(regressor.feature_names_in_) == FEATURES
    inputs = pd.read_csv(ARTIFACTS / "test_readings.csv.gz")
    predictions = pd.read_csv(ARTIFACTS / "test_predictions.csv")
    assert set(inputs.batch) == {9, 10}
    keys = ["batch", "source_row", "gas_id", "concentration_ppmv"]
    pd.testing.assert_frame_equal(inputs[keys], predictions[keys])
    for batch, reading_block in inputs.groupby("batch"):
        sample = reading_block.iloc[-1]
        with (RAW / f"batch{batch}.dat").open() as source:
            line = next(islice(source, int(sample.source_row) - 1, None))
        gas, ppmv, features = parse_row(line)
        assert (gas, ppmv) == (sample.gas_id, sample.concentration_ppmv)
        np.testing.assert_allclose(features, sample[FEATURES].to_numpy(dtype=float))
    np.testing.assert_array_equal(classifier.predict(inputs[FEATURES]), predictions.predicted_gas_id)
    np.testing.assert_allclose(regressor.predict(inputs[FEATURES]),
                               predictions.estimated_concentration_ppmv)
    print("Verified raw rows, feature indexing, chronological isolation and saved predictions.")

    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    assert not app.exception and len(app.metric) == 2
    assert app.metric[0].value == GASES[int(predictions.iloc[0].predicted_gas_id)]
    assert app.metric[1].value == f"{predictions.iloc[0].estimated_concentration_ppmv:,.2f} ppmv"
    app.checkbox[0].check().run()
    assert not app.exception and len(app.metric) == 5
    app.selectbox[0].select(10).run()
    app.selectbox[1].select(2).run()
    sample = predictions[(predictions.batch == 10) & (predictions.source_row == 2)].iloc[0]
    assert not app.exception and app.metric[4].value == f"{sample.absolute_error_ppmv:,.2f} ppmv"
    app.segmented_control[0].set_value("Batch Performance").run()
    assert not app.exception and len(app.get("vega_lite_chart")) == 4
    app.selectbox[0].select("10").run()
    assert not app.exception and len(app.dataframe) == 3
    app.segmented_control[0].set_value("Model Comparison").run()
    assert not app.exception and len(app.dataframe) == 2 and len(app.tabs) == 2
    assert len(app.get("vega_lite_chart")) == 1
    assert set(app.dataframe[0].value.Model) == set(classification)
    assert set(app.dataframe[1].value.Model) == set(regression)
    print("Verified Streamlit prediction, reveal control, batch charts and model comparison.")

    from run_experiments import OUTPUT

    if OUTPUT.is_file():
        app.segmented_control[0].set_value("Drift Lab").run()
        assert not app.exception and len(app.dataframe) == 2 and len(app.metric) == 4
        app.segmented_control[1].set_value("Sensor Feature Shift").run()
        app.selectbox[1].select("Acetone").run()
        assert not app.exception and len(app.dataframe[0].value) == len(FEATURES)
        app.segmented_control[1].set_value("Recalibration").run()
        app.segmented_control[2].set_value(100).run()
        assert not app.exception and len(app.dataframe[0].value) == 4
        app.segmented_control[1].set_value("Gas-Aware Estimation").run()
        assert not app.exception and len(app.tabs) == 3
        app.segmented_control[1].set_value("K-means Explorer").run()
        for mode in ("Actual gas", "Batch"):
            app.segmented_control[2].set_value(mode).run()
            assert not app.exception and len(app.get("vega_lite_chart")) == 1
        print("Verified all five Drift Lab views and their interactive controls.")


if __name__ == "__main__":
    main()
