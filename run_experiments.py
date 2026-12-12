"""Build the retrospective dashboard analyses from the original batch split."""
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from prepare_data import ARTIFACTS, FEATURES, GASES, load_and_audit, stage_raw
from train import DEV, SEED, TEST, classification_metrics, regression_metrics, regressors

OUTPUT = ARTIFACTS / "experiments.joblib"
FRACTIONS = (0, 25, 50, 100)


def evaluate(actual, gas, concentration):
    return {
        "Macro F1": classification_metrics(actual.gas_id, gas)["macro_f1"],
        "MAE (ppmv)": regression_metrics(actual.concentration_ppmv, concentration)["mae_ppmv"],
    }


def recalibrate(dev, test, classifier, regressor):
    pool = test[test.batch == 9].sample(frac=1, random_state=SEED)
    final = test[test.batch == 10]
    results = []
    for fraction in FRACTIONS:
        count = round(len(pool) * fraction / 100)
        if count:
            adapt = pd.concat([dev, pool.iloc[:count]])
            gas_model = clone(classifier).fit(adapt[FEATURES], adapt.gas_id)
            concentration_model = clone(regressor).fit(adapt[FEATURES], adapt.concentration_ppmv)
        else:
            gas_model, concentration_model = classifier, regressor
        scores = evaluate(final, gas_model.predict(final[FEATURES]),
                          concentration_model.predict(final[FEATURES]))
        results.append({"Batch 9 used (%)": fraction, "Adaptation readings": count,
                        "Batch 10 readings": len(final), **scores})
        print(f"Recalibration {fraction}%: {scores}", flush=True)
    return results


def gas_aware(dev, test, predicted_gas, global_prediction):
    models = {}
    for gas in GASES:
        rows = dev[dev.gas_id == gas]
        models[gas] = regressors()["SVR"].fit(rows[FEATURES], rows.concentration_ppmv)

    def route(labels):
        estimates = np.empty(len(test))
        for gas, model in models.items():
            mask = np.asarray(labels) == gas
            if mask.any():
                estimates[mask] = model.predict(test.loc[mask, FEATURES])
        return estimates

    return {"Global SVR": global_prediction, "SVR routed by predicted gas": route(predicted_gas),
            "SVR routed by actual gas (diagnostic)": route(test.gas_id)}


def main():
    stage_raw()
    data = load_and_audit()
    dev, test = data[data.batch.isin(DEV)], data[data.batch.isin(TEST)]
    classifier = joblib.load(ARTIFACTS / "classifier.joblib")
    regressor = joblib.load(ARTIFACTS / "regressor.joblib")
    predictions = pd.read_csv(ARTIFACTS / "test_predictions.csv")
    keys = ["batch", "source_row", "gas_id", "concentration_ppmv"]
    pd.testing.assert_frame_equal(test[keys].reset_index(drop=True), predictions[keys])
    gas = classifier.predict(test[FEATURES])
    concentration = regressor.predict(test[FEATURES])
    np.testing.assert_array_equal(gas, predictions.predicted_gas_id)
    np.testing.assert_allclose(concentration, predictions.estimated_concentration_ppmv)
    recalibration = recalibrate(dev, test, classifier, regressor)
    routes = gas_aware(dev, test, gas, concentration)
    scaler = StandardScaler().fit(dev[FEATURES])
    kmeans = KMeans(n_clusters=len(GASES), n_init=20, random_state=SEED)
    kmeans.fit(scaler.transform(dev[FEATURES]))
    clusters = kmeans.predict(scaler.transform(data[FEATURES]))
    coordinates = pd.read_csv(ARTIFACTS / "pca_coordinates.csv")
    np.testing.assert_array_equal(coordinates.batch, data.batch)
    coordinates["cluster"] = clusters + 1
    coordinates["gas"] = data.gas_id.map(GASES)
    alignment = {}
    for name, rows in [("Training batches 1–8", dev), ("Held-out batches 9–10", test)]:
        alignment[name] = {
            "Gas type ARI": adjusted_rand_score(rows.gas_id, clusters[rows.index]),
            "Batch ARI": adjusted_rand_score(rows.batch, clusters[rows.index]),
        }
    temporary = OUTPUT.with_suffix(".tmp")
    joblib.dump({"readings": data, "predictions": predictions, "recalibration": recalibration,
                 "routes": routes, "clusters": coordinates, "alignment": alignment},
                temporary, compress=3)
    temporary.replace(OUTPUT)
    print(f"Saved {OUTPUT.name}", flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
