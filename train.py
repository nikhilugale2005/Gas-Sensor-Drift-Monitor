"""Run chronological validation, then fit and evaluate the two winners."""
import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (classification_report, confusion_matrix, f1_score,
                             mean_absolute_error, r2_score, root_mean_squared_error)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

from prepare_data import ARTIFACTS, FEATURES, GASES, load_and_audit, stage_raw

SEED = 42
K_VALUES = (1, 3, 5, 7, 9, 11, 15, 21, 31)
DEV = list(range(1, 9))
TEST = [9, 10]
VALIDATION = list(range(3, 9))
LABEL_POLICY = ("Macro F1 averages only classes with true samples in the evaluated block. "
                "Predictions into absent classes still count as misses for the true class. "
                "The confusion matrix and class report always show all six classes.")


def classification_metrics(actual, predicted):
    labels = list(GASES)
    return {
        "macro_f1": f1_score(actual, predicted, labels=np.unique(actual),
                             average="macro", zero_division=0),
        "confusion_matrix": confusion_matrix(actual, predicted, labels=labels).tolist(),
        "per_class": classification_report(actual, predicted, labels=labels,
                                           target_names=list(GASES.values()),
                                           output_dict=True, zero_division=0),
    }


def regression_metrics(actual, predicted):
    return {
        "mae_ppmv": mean_absolute_error(actual, predicted),
        "rmse_ppmv": root_mean_squared_error(actual, predicted),
        "r2": r2_score(actual, predicted) if len(actual) >= 2 and np.ptp(actual) > 0 else None,
    }


def classifiers(k):
    return {
        "Logistic regression": make_pipeline(StandardScaler(),
                                              LogisticRegression(max_iter=3000, C=1)),
        "Logistic regression + PCA": make_pipeline(
            StandardScaler(), PCA(n_components=32, random_state=SEED),
            LogisticRegression(max_iter=3000, C=1)),
        "Gaussian Naive Bayes": make_pipeline(StandardScaler(), GaussianNB()),
        "KNN (scaled)": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k)),
        "Decision tree": make_pipeline(DecisionTreeClassifier(max_depth=12, min_samples_leaf=5,
                                                              random_state=SEED)),
        "SVM (scaled)": make_pipeline(StandardScaler(), SVC(C=10, gamma="scale")),
        "KNN (unscaled)": make_pipeline(KNeighborsClassifier(n_neighbors=k)),
        "SVM (scaled + PCA)": make_pipeline(StandardScaler(), PCA(n_components=32,
                                            random_state=SEED), SVC(C=10, gamma="scale")),
        "Most-frequent baseline": make_pipeline(DummyClassifier(strategy="most_frequent")),
    }


def regressors():
    return {
        "Linear regression": make_pipeline(StandardScaler(), LinearRegression()),
        "Polynomial regression (degree 2)": make_pipeline(
            StandardScaler(), PCA(n_components=16, random_state=SEED),
            PolynomialFeatures(degree=2, include_bias=False), StandardScaler(), Ridge(alpha=10)),
        "SVR": make_pipeline(StandardScaler(), SVR(C=100, epsilon=5, gamma="scale")),
        "Median baseline": make_pipeline(DummyRegressor(strategy="median")),
    }


def validation(data, folds, factories, target, metric_function, score):
    from sklearn.base import clone

    results = {}
    for name, candidate in factories.items():
        started = time.monotonic()
        scores = []
        for fold in folds:
            train = data[data.batch.isin(fold["train_batches"])]
            valid = data[data.batch == fold["validation_batch"]]
            model = clone(candidate).fit(train[FEATURES], train[target])
            predictions = model.predict(valid[FEATURES])
            scores.append({"validation_batch": fold["validation_batch"], "samples": len(valid),
                           **metric_function(valid[target], predictions)})
        results[name] = {"mean_score": float(np.mean([row[score] for row in scores])),
                         "folds": scores}
        print(f"{name}: {score}={results[name]['mean_score']:.4f} "
              f"({time.monotonic() - started:.1f}s)", flush=True)
    return results


def main():
    stage_raw()
    data = load_and_audit()
    dev, test = data[data.batch.isin(DEV)], data[data.batch.isin(TEST)]
    folds = [{"train_batches": list(range(1, batch)), "validation_batch": batch,
              "missing_validation_gases": [
                  name for gas, name in GASES.items()
                  if gas not in data.loc[data.batch == batch, "gas_id"].unique()]}
             for batch in VALIDATION]
    assert max(DEV) < min(TEST) and len(dev) + len(test) == len(data)
    for fold in folds:
        train_batches, valid_batch = fold["train_batches"], fold["validation_batch"]
        assert max(train_batches) < valid_batch and valid_batch in DEV
        assert set(dev.loc[dev.batch.isin(train_batches), "gas_id"]) == set(GASES)

    # Tune on development folds only. Keep K identical for the scaling comparison.
    grid = {k: classifiers(k)["KNN (scaled)"] for k in K_VALUES}
    search = validation(dev, folds, grid, "gas_id", classification_metrics, "macro_f1")
    best_k = max(K_VALUES, key=lambda k: (search[k]["mean_score"], -k))
    classification, regression = classifiers(best_k), regressors()
    class_results = validation(dev, folds, classification, "gas_id",
                               classification_metrics, "macro_f1")
    reg_results = validation(dev, folds, regression, "concentration_ppmv",
                             regression_metrics, "mae_ppmv")
    class_winner = max((n for n in classification if n != "Most-frequent baseline"),
                       key=lambda name: class_results[name]["mean_score"])
    reg_winner = min((n for n in regression if n != "Median baseline"),
                     key=lambda name: reg_results[name]["mean_score"])
    classifier = classification[class_winner].fit(dev[FEATURES], dev.gas_id)
    regressor = regression[reg_winner].fit(dev[FEATURES], dev.concentration_ppmv)
    predictions = test[["batch", "source_row", "gas_id", "concentration_ppmv"]].copy()
    predictions["predicted_gas_id"] = classifier.predict(test[FEATURES])
    predictions["estimated_concentration_ppmv"] = regressor.predict(test[FEATURES])
    predictions["absolute_error_ppmv"] = (
        predictions.concentration_ppmv - predictions.estimated_concentration_ppmv).abs()

    final = {}
    for label, subset in [("Combined", predictions), *predictions.groupby("batch")]:
        final[str(label)] = {
            "samples": len(subset),
            "gas_coverage": {name: int((subset.gas_id == gas).sum()) for gas, name in GASES.items()},
            "classification": classification_metrics(subset.gas_id, subset.predicted_gas_id),
            "regression": regression_metrics(subset.concentration_ppmv,
                                             subset.estimated_concentration_ppmv),
        }
    plot_pipeline = make_pipeline(StandardScaler(), PCA(n_components=2, random_state=SEED))
    plot_pipeline.fit(dev[FEATURES])
    coordinates = plot_pipeline.transform(data[FEATURES])
    pd.DataFrame({"batch": data.batch, "pc1": coordinates[:, 0], "pc2": coordinates[:, 1]}
                 ).to_csv(ARTIFACTS / "pca_coordinates.csv", index=False)
    joblib.dump(classifier, ARTIFACTS / "classifier.joblib", compress=3)
    joblib.dump(regressor, ARTIFACTS / "regressor.joblib", compress=3)
    predictions.to_csv(ARTIFACTS / "test_predictions.csv", index=False)
    test.to_csv(ARTIFACTS / "test_readings.csv.gz", index=False, compression="gzip")
    report = {
        "development_batches": DEV, "test_batches": TEST, "development_samples": len(dev),
        "folds": folds, "label_policy": LABEL_POLICY, "feature_columns": FEATURES,
        "selection_policy": "Equal fold weights. Exclude dummy baselines. Prefer smaller K and first listed model on ties.",
        "knn_search": {"best_k": best_k, "scores": [
            {"k": k, "mean_macro_f1": result["mean_score"],
             "fold_macro_f1": [row["macro_f1"] for row in result["folds"]]}
            for k, result in search.items()]},
        "selected_classifier": class_winner, "selected_regressor": reg_winner,
        "validation_classification": class_results, "validation_regression": reg_results,
        "final_test": final,
        "pca_variance_ratio": plot_pipeline[-1].explained_variance_ratio_.tolist(),
    }
    (ARTIFACTS / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False),
                                           encoding="utf-8")
    print(f"Final test: {class_winner} F1={final['Combined']['classification']['macro_f1']:.4f}; "
          f"{reg_winner} MAE={final['Combined']['regression']['mae_ppmv']:.2f} ppmv", flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
