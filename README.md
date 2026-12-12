# Gas Sensor Drift Monitor

Replay saved chemical-sensor readings to predict gas type and estimate concentration in ppmv. The app uses two saved scikit-learn pipelines and works offline once the artifacts are present.

## Run the notebook in VS Code

Open this folder in VS Code with the Python and Jupyter extensions. Open
[Gas_Sensor_Drift_Monitor.ipynb](Gas_Sensor_Drift_Monitor.ipynb), choose **Select Kernel → Python Environments → .venv** (Python 3.11), then choose **Run All**.
On a fresh machine, create the environment as shown below and install the notebook dependencies with
`./.venv/Scripts/python.exe -m pip install -r requirements-notebook.txt`.

Keep the notebook beside `prepare_data.py` and the dataset. It trains in memory, refreshes
`artifacts/audit.json` and leaves the dashboard models unchanged. No Streamlit server is needed.
To explore a different reading, edit `batch, sample` in section 5. Set `gas_filter` in section 6
to inspect prediction errors for one gas. Sections 7–10 cover the retrospective Drift Lab analyses.

## Run on Windows

Open PowerShell in the project root. Use Python 3.11. On a fresh checkout or extracted copy, run:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe prepare_data.py
.\.venv\Scripts\python.exe train.py
.\.venv\Scripts\python.exe run_experiments.py
.\.venv\Scripts\python.exe verify.py
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501). With the environment and artifacts already present, run just the last command. The preparation script checks `data/raw` first, copies any existing batches from `data`, and extracts missing batches from the project's ZIP. If neither local source is available it uses the official UCI download.

## Data and audit

Each of the 13,910 rows starts with a gas ID and a concentration separated by a semicolon. It then contains 128 indexed feature values from 16 sensors. The loader reconstructs the feature order by index and rejects invalid targets, missing or duplicate indices, and nonfinite values. Batch ID comes from the filename and sample number comes from the source line.

| Raw ID | Gas | Observed range (ppmv) | UCI summary range (ppmv) |
|---:|---|---:|---:|
| 1 | Ethanol | 2.5–600 | 10–600 |
| 2 | Ethylene | 2.5–300 | 10–300 |
| 3 | Ammonia | 2.5–1,000 | 50–1,000 |
| 4 | Acetaldehyde | 2.5–300 | 5–500 |
| 5 | Acetone | 10–1,000 | 12–1,000 |
| 6 | Toluene | 1–230 | 10–100 |

All ten batch totals match UCI, with zero invalid rows. The published count table differs in 44 per-gas cells. Its count columns match raw IDs in the order 3, 4, 5, 2, 1, 6. The project follows the UCI file-format section's explicit ID mapping and ethanol example. All six overall concentration ranges also differ from the UCI summary. The experiment uses the concentration values as recorded. See `artifacts/audit.json` for every discrepancy and each batch's per-gas counts and ranges.

Source: Vergara, A. (2012). [Gas Sensor Array Drift at Different Concentrations](https://doi.org/10.24432/C5MK6M), UCI Machine Learning Repository. Related papers: Vergara et al. (2012), *Chemical gas sensor drift compensation using classifier ensembles*, and Rodríguez-Luján et al. (2014), *On the calibration of sensor arrays for pattern recognition using the minimal number of experiments*.

## Experiment

Batches 1–8 are development data (9,840 readings). Batches 9–10 are final test data (4,070 readings). Within development, use expanding-window folds 1–2 → 3, 1–3 → 4, 1–4 → 5, 1–5 → 6, 1–6 → 7 and 1–7 → 8. Every training fold includes all six gases. Toluene has no true examples in validation batches 3–5. The first two batches seed training and are outside validation scoring.

Each model receives only the 128 sensor features. The classifier learns gas ID and the regressor learns concentration independently. Each scaler and model PCA is fitted on that fold's training data. The eight classifiers compete on mean macro F1 and the three regressors on mean MAE, with equal weight per fold. Dummy baselines are excluded. These validation scores guide selection, so use batches 9 and 10 for final performance.

Scaled KNN tests K = 1, 3, 5, 7, 9, 11, 15, 21 and 31 on those six folds, favoring smaller K on ties. The winner (5) also sets the unscaled comparison's neighborhood size. The Model Comparison chart and downloadable validation JSON show the search results.

Logistic regression uses the same settings with and without 32-component PCA. Gaussian Naive Bayes models continuous readings with a separate Gaussian per feature and gas, assuming conditional independence. Correlated sensor responses can violate this assumption.

Polynomial regression tests whether nonlinear responses help estimate concentration. It reduces standardized readings to 16 principal components, expands them into 152 linear, squared and interaction terms, standardizes the terms and fits ridge regression (alpha = 10). This limits dimensionality compared with expanding all 128 inputs. This particular pipeline performed worse than linear regression and the median baseline.

Macro F1 averages the gases with true samples in the evaluated block. A prediction into an absent class still counts as a miss for the true gas. The per-class report and confusion matrix always show all six gases, with zero support visible and undefined precision or recall represented as zero by convention. Regression R² is undefined for a constant target or fewer than two samples. MAE and RMSE use ppmv.

### Validation

| Gas classifier | Mean macro F1 |
|---|---:|
| Logistic regression | 0.8290 |
| Logistic regression with PCA | 0.8267 |
| Gaussian Naive Bayes | 0.5873 |
| KNN with scaling | 0.8047 |
| Decision tree | 0.6472 |
| **Scaled SVM** | **0.8672** |
| KNN without scaling | 0.7296 |
| Scaled SVM with 32-component PCA | 0.8612 |
| Most-frequent baseline | 0.0600 |

| Concentration regressor | Mean MAE (ppmv) |
|---|---:|
| Linear regression | 60.26 |
| Polynomial regression (degree 2) | 97.49 |
| **SVR** | **32.45** |
| Median baseline | 68.00 |

Both SVM variants use an RBF kernel, C=10 and the same `gamma="scale"` rule, which computes gamma from the representation passed to SVM. The dashboard's 2D PCA is a separate visualization. Its scaler and PCA fit on development data and transform the held-out batches on those same axes.

### Final test

The selected SVM and SVR were refitted on batches 1–8. The same saved held-out predictions produce the per-batch and pooled metrics below.

| Test block | Readings | Macro F1 | MAE (ppmv) | RMSE (ppmv) | R² |
|---|---:|---:|---:|---:|---:|
| Batch 9 | 470 | 0.7509 | 20.02 | 26.17 | 0.718 |
| Batch 10 | 3,600 | 0.7325 | 108.12 | 200.17 | 0.475 |
| Combined | 4,070 | 0.7408 | 97.95 | 188.46 | 0.500 |

The pooled score comes from all test predictions together. Batch 10 had much larger concentration errors. Gas mix and concentration ranges also change across batches, so these scores establish an observed performance difference. The experiment does not isolate its cause.

## Viva demo

1. Open **Predict a Reading**. Select batch 9 and sample 1, then reveal the actual values. Explain why the models use the same sensor features but learn different targets. Show the absolute concentration error in ppmv.
2. Open **Batch Performance**. Compare batch 9 with batch 10, inspect the confusion matrix and class support, and use the PCA plot to show how sensor features are distributed across collections.
3. Open **Model Comparison**. Explain expanding windows, how scaling changes KNN's distance calculation, and how PCA changed SVM's validation score. Explain that model selection ended before batches 9 and 10 were scored.

## Saved outputs

**Drift Lab** uses results generated by `run_experiments.py`. It includes a per-gas error
breakdown, a feature-shift ranking with optional gas and concentration-band matching,
retrospective Batch 9 adaptation evaluated on Batch 10, gas-specific SVR routing,
and a training-fitted K-means explorer on the shared PCA projection. The app loads
precomputed results from `artifacts/experiments.joblib`. Regenerate them after retraining.

- `artifacts/audit.json` contains validation of source rows, coverage, and range discrepancies.
- `artifacts/metrics.json` contains splits, validation scores and detailed class metrics, held-out results, and PCA variance.
- `artifacts/classifier.joblib` and `artifacts/regressor.joblib` are the fitted pipelines.
- `artifacts/test_predictions.csv`, `artifacts/test_readings.csv.gz`, and `artifacts/pca_coordinates.csv` support the demo and result checks.

`verify.py` checks real source rows, chronological split isolation, prediction reproducibility, and all three screens with Streamlit AppTest.
