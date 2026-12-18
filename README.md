# Fraud Detection in Insurance Claims — Imbalanced Classification Benchmark

> A 10-model benchmark for flagging fraudulent vehicle insurance claims, with SMOTE oversampling for the rare fraud class and a decision-threshold sweep that makes the precision/recall trade-off explicit.

![Python](https://img.shields.io/badge/Python-3.x-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-green)
![imbalanced-learn](https://img.shields.io/badge/imbalanced--learn-SMOTE-orange)
![LightGBM](https://img.shields.io/badge/LightGBM-best%20model-blueviolet)
![License](https://img.shields.io/badge/License-MIT-brightgreen)
[![Open in Colab](https://img.shields.io/badge/Open%20in-Colab-yellow)](https://colab.research.google.com/github/KartikPalsetty/Fraud-Detection-in-Insurance-Claims/blob/main/Fraud_Detection_in_Insurance_Claims.ipynb)

---

## What It Does

Only **5.99%** of the 15,420 claims in this dataset are fraudulent, which is what makes the problem hard. A model can reach ~94% accuracy by approving every claim. This project trains and compares **10 classifiers** on the same SMOTE-balanced training set. It ranks them by ROC-AUC on a held-out test set, then sweeps the decision threshold of the best model, so you can see how many frauds are caught at each false-alarm level.

The best model, **LightGBM, reaches ROC-AUC 0.963**. At the default 0.5 threshold it is precise (0.82) but catches only **32% of frauds**. The threshold sweep shows that a 0.2 threshold raises recall to 0.75 and lifts F1 from 0.47 to 0.67.

| Capability | Implementation |
|------------|----------------|
| Data loading | Hugging Face and URL attempts, then a Colab CSV/ZIP upload (Kaggle vehicle-claim fraud data) |
| Target detection | Keyword search over column names (`fraud`, `fraud_reported`, `label`, ...), then a binary-column fallback |
| Preprocessing | Mode/median imputation, date-column expansion, `LabelEncoder` for categoricals, `StandardScaler` |
| Class imbalance | `SMOTE` on the training split only, with the test set left at its natural 6% fraud rate |
| Model benchmark | 10 classifiers: linear, kernel, instance-based, bagging, boosting and neural |
| Evaluation | Accuracy, precision, recall, F1, ROC-AUC, confusion matrix, classification report |
| Threshold analysis | Precision / recall / F1 for thresholds 0.1 to 0.8 on the best model |
| Inference | Pickled bundle (`fraud_detector.pkl`) plus a `predict_fraud()` helper and an interactive CLI loop |

---

## Architecture

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/architecture-dark.png">
  <img alt="Pipeline: claims CSV to preprocessing, SMOTE training of 10 classifiers, ROC-AUC ranking, threshold sweep and a pickled predictor" src="assets/architecture-light.png" width="100%">
</picture>

The whole pipeline lives in one notebook cell and runs top to bottom in five stages:

**1. Data Loading** — a fallback chain for the claims table:
- Tries two Hugging Face datasets, then two public CSV URLs
- Falls back to `google.colab.files.upload()` and accepts a CSV or a ZIP, which it extracts and globs for `*.csv`
- The published run used the Kaggle *Vehicle Claim Fraud Detection* upload: 15,420 rows × 33 columns, target `FraudFound_P`

**2. Preprocessing** — turns mixed-type claim records into a numeric matrix:
- Maps the target to a binary `fraud_label`
- Imputes with the column mode or median (the published run had no missing values)
- Detects date-like string columns and expands them into year / month / day / day-of-week
- Fits a `LabelEncoder` on each of the 24 categorical columns, which gives 32 features with the 8 numeric columns
- Uses `train_test_split(test_size=0.2, stratify=y, random_state=42)`, then fits `StandardScaler` on the training split only

**3. Imbalance Handling** — `SMOTE(random_state=42)` oversamples the training split from 738 to 11,598 fraud rows. This matches the 11,598 legitimate rows. The test split is never resampled.

**4. Model Benchmark** — 10 classifiers trained on the same resampled data:
- Linear / kernel / instance: `LogisticRegression`, `SVC` (RBF), `KNeighborsClassifier`
- Bagging: `RandomForestClassifier`, `ExtraTreesClassifier`
- Boosting: `XGBClassifier`, `LGBMClassifier`, `GradientBoostingClassifier`, `AdaBoostClassifier`
- Neural: `MLPClassifier` (128-64-32, early stopping)
- Results go into a `comparison_df` sorted by ROC-AUC. The top row becomes `best_model`

**5. Evaluation and Serving** — on the best model:
- Classification report, confusion matrix and business metrics (fraud detection rate, false-alarm rate, specificity)
- Feature importance (`feature_importances_`) and a threshold sweep over `np.arange(0.1, 0.9, 0.1)`
- Saves `{model, scaler, label_encoders, feature_cols}` to `fraud_detector.pkl` and exposes `predict_fraud()` plus an interactive command loop

---

## Results

All numbers come from the saved outputs of `Fraud_Detection_in_Insurance_Claims.ipynb`. The test set has **3,084 claims (2,899 legitimate, 185 fraud)** from a single stratified 80/20 split with `random_state=42`.

### Model Comparison (default 0.5 threshold, sorted by ROC-AUC)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|-------|---------:|----------:|-------:|---:|--------:|
| **LightGBM** | **95.53%** | 0.822 | 0.324 | **0.465** | **0.963** |
| XGBoost | 94.91% | **0.850** | 0.184 | 0.302 | 0.947 |
| Gradient Boosting | 94.39% | 0.750 | 0.097 | 0.172 | 0.914 |
| Extra Trees | 85.57% | 0.192 | 0.438 | 0.267 | 0.814 |
| Random Forest | 92.54% | 0.253 | 0.124 | 0.167 | 0.809 |
| Logistic Regression | 61.45% | 0.128 | **0.930** | 0.224 | 0.804 |
| AdaBoost | 72.34% | 0.133 | 0.654 | 0.221 | 0.775 |
| SVM | 82.88% | 0.151 | 0.400 | 0.219 | 0.774 |
| Neural Network | 90.47% | 0.157 | 0.135 | 0.145 | 0.752 |
| KNN | 75.10% | 0.125 | 0.524 | 0.202 | 0.717 |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/model_auc-dark.png">
  <img alt="ROC-AUC for the 10 classifiers; LightGBM highest at 0.963" src="assets/model_auc-light.png" width="100%">
</picture>

### Why Accuracy Is the Wrong Headline

2,899 of the 3,084 test claims are legitimate, so a classifier that never flags fraud scores about 94% accuracy. The high-accuracy models (LightGBM, XGBoost, Gradient Boosting, Random Forest) all miss most of the fraud at 0.5. Logistic Regression shows the opposite failure: it catches 93% of fraud, but only 13% of its alerts are real fraud. Ranking by ROC-AUC and then tuning the threshold is what turns these scores into a usable operating point.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/accuracy_vs_recall-dark.png">
  <img alt="Accuracy and fraud recall per model at the 0.5 threshold" src="assets/accuracy_vs_recall-light.png" width="80%">
</picture>

### Best Model — LightGBM at Threshold 0.5

| | Predicted Legitimate | Predicted Fraud |
|---|---:|---:|
| **Actual Legitimate** | 2,886 | 13 |
| **Actual Fraud** | 125 | 60 |

| Metric | Value |
|--------|------:|
| Fraud detection rate (recall) | 32.43% |
| False-alarm rate | 0.45% |
| Specificity | 99.55% |
| Fraud-class precision / recall / F1 | 0.82 / 0.32 / 0.47 |
| Macro-average F1 | 0.72 |

At this threshold the model raises very few false alarms (13), but it lets **125 of 185 frauds through**.

### Precision / Recall Trade-off

| Threshold | Precision | Recall | F1 |
|----------:|----------:|-------:|---:|
| 0.1 | 0.418 | **0.865** | 0.563 |
| **0.2** | 0.610 | 0.751 | **0.673** |
| 0.3 | 0.687 | 0.557 | 0.615 |
| 0.4 | 0.755 | 0.416 | 0.537 |
| 0.5 (default) | 0.822 | 0.324 | 0.465 |
| 0.6 | 0.829 | 0.184 | 0.301 |
| 0.7 | **0.913** | 0.114 | 0.202 |
| 0.8 | 0.875 | 0.038 | 0.073 |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/threshold_sweep-dark.png">
  <img alt="LightGBM precision, recall and F1 across decision thresholds 0.1 to 0.8" src="assets/threshold_sweep-light.png" width="100%">
</picture>

Lowering the threshold to 0.2 more than doubles recall (0.32 → 0.75) while precision stays at 0.61. In this sweep it is the best F1 operating point. The right threshold in production depends on the relative cost of an investigation and a missed fraud. This sweep ran on the test set itself (see [Honest Limitations](#honest-limitations)).

### ROC Curves (original notebook figure)

<img alt="ROC curves for all 10 classifiers from the notebook run" src="assets/notebook-roc-curves.png" width="70%">

### Feature Importance

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/feature_importance-dark.png">
  <img alt="LightGBM top-15 feature importance by split count; PolicyNumber ranks first" src="assets/feature_importance-light.png" width="80%">
</picture>

`PolicyNumber` ranks first by a wide margin (1,059 splits against 509 for `Month`). A policy number is an identifier, not a claim attribute, and the notebook's correlation heatmap shows it tracks `Year` closely. Its top rank points to a likely shortcut (row order or time leakage) rather than a fraud signal. The headline AUC should be read with this in mind.

---

## Project Structure

```
Fraud-Detection-in-Insurance-Claims/
│
├── Fraud_Detection_in_Insurance_Claims.ipynb   # Full pipeline in one Colab cell, with saved outputs
├── assets/
│   ├── architecture.mmd                        # Mermaid source for the pipeline diagram
│   ├── architecture-light.png / .svg           # Pipeline diagram (light theme)
│   ├── architecture-dark.png / .svg            # Pipeline diagram (dark theme)
│   ├── model_auc-light.png / -dark.png         # ROC-AUC by model
│   ├── accuracy_vs_recall-light.png / -dark.png
│   ├── threshold_sweep-light.png / -dark.png   # LightGBM threshold sweep
│   ├── feature_importance-light.png / -dark.png
│   └── notebook-roc-curves.png                 # ROC curves cropped from the notebook output
├── requirements.txt                            # Packages imported by the notebook
├── LICENSE                                     # MIT
└── README.md
```

The charts in `assets/` are re-plotted from the numbers printed in the notebook's saved outputs. The dataset and `fraud_detector.pkl` are not committed. The notebook loads the data and writes the pickle at runtime.

---

## Quickstart — Google Colab

[![Open in Colab](https://img.shields.io/badge/Open%20in-Colab-yellow)](https://colab.research.google.com/github/KartikPalsetty/Fraud-Detection-in-Insurance-Claims/blob/main/Fraud_Detection_in_Insurance_Claims.ipynb)

**Step 1** — Download the [Vehicle Claim Fraud Detection](https://www.kaggle.com/datasets/shivamb/vehicle-claim-fraud-detection) dataset from Kaggle (the ZIP is fine)

**Step 2** — Open the notebook in Colab with the badge above and run the single cell. It installs its own dependencies:
```python
os.system('pip install -q scikit-learn pandas numpy matplotlib seaborn imbalanced-learn xgboost lightgbm catboost shap tqdm')
```

**Step 3** — When the automatic sources fail and the **MANUAL DATASET UPLOAD** prompt appears, upload the CSV or ZIP

**Step 4** — Training all 10 models took about 3 minutes in the published run (SVM is the slowest). Results, charts and `fraud_detector.pkl` are produced in order

**Step 5** — The cell ends in an interactive loop. Type `stats`, `sample`, `threshold` or `predict`, and `quit` to finish

---

## Quickstart — Local

```bash
git clone https://github.com/KartikPalsetty/Fraud-Detection-in-Insurance-Claims.git
cd Fraud-Detection-in-Insurance-Claims
pip install -r requirements.txt jupyter
jupyter notebook Fraud_Detection_in_Insurance_Claims.ipynb
```

The upload fallback uses `google.colab`, which is not available locally. Before running, point the loader at your downloaded CSV by replacing the `files.upload()` block with:

```python
df = pd.read_csv("path/to/your/vehicle_claims.csv")
dataset_loaded = True
```

---

## Usage

Once the cell has run, everything below is available in the notebook namespace.

### Inspect the Benchmark

```python
print(comparison_df.to_string(index=False))      # all 10 models, sorted by ROC-AUC
print(best_model_name)                           # 'LightGBM' in the published run
print(threshold_df)                              # precision / recall / F1 per threshold
```

### Apply a Custom Decision Threshold

```python
y_proba_best = results[best_model_name]["probabilities"]
y_pred_02    = (y_proba_best >= 0.2).astype(int)  # best-F1 point in the sweep
print(classification_report(y_test, y_pred_02, target_names=["Legitimate", "Fraud"]))
```

### Score a Single Claim

```python
pred, prob = predict_fraud({                     # partial record for illustration
    "Make": "Honda",
    "AccidentArea": "Urban",
    "Fault": "Policy Holder",
    "Age": 34,
    "DriverRating": 2,
})
print("FRAUD" if pred == 1 else "LEGITIMATE", f"{prob:.1%}")
```

`predict_fraud()` label-encodes known categoricals, fills every missing feature with `0`, scales the row and returns `(prediction, fraud_probability)` at the default 0.5 threshold.

### Reload the Saved Model

```python
import pickle

with open("fraud_detector.pkl", "rb") as f:
    bundle = pickle.load(f)

model, scaler   = bundle["model"], bundle["scaler"]
label_encoders  = bundle["label_encoders"]
feature_cols    = bundle["feature_cols"]
```

### Interactive Commands

| Command | What it does |
|---------|--------------|
| `stats` | Best model, ROC-AUC, fraud detection rate, false-alarm rate, dataset size |
| `sample` | Random test claim with true label, prediction and fraud probability |
| `threshold` | Precision / recall / F1 at a threshold you type in |
| `predict` | Prompts for the first 5 feature values and runs `predict_fraud()` |
| `quit` | Exits the loop |

---

## Configuration

The settings below are hard-coded in the notebook (abridged; `n_jobs` and `verbose` flags omitted):

```python
train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
SMOTE(random_state=42)                                   # applied to the training split only

models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, class_weight='balanced'),
    'Random Forest':       RandomForestClassifier(n_estimators=200, max_depth=15, class_weight='balanced'),
    'XGBoost':             XGBClassifier(n_estimators=200, max_depth=8, learning_rate=0.1, eval_metric='logloss'),
    'LightGBM':            LGBMClassifier(n_estimators=200, max_depth=8, learning_rate=0.1, class_weight='balanced'),
    'Gradient Boosting':   GradientBoostingClassifier(n_estimators=150, max_depth=6, learning_rate=0.1),
    'Extra Trees':         ExtraTreesClassifier(n_estimators=200, max_depth=15, class_weight='balanced'),
    'AdaBoost':            AdaBoostClassifier(n_estimators=100, learning_rate=0.5),
    'KNN':                 KNeighborsClassifier(n_neighbors=5, weights='distance'),
    'SVM':                 SVC(kernel='rbf', probability=True, class_weight='balanced'),
    'Neural Network':      MLPClassifier(hidden_layer_sizes=(128, 64, 32), max_iter=500, early_stopping=True),
}                                                        # all with random_state=42 where supported

thresholds         = np.arange(0.1, 0.9, 0.1)            # threshold sweep grid
investigation_cost = 500                                 # cost-benefit assumption per false alarm
```

---

## Tech Stack

| Package | Purpose |
|---------|---------|
| `pandas` / `numpy` | Data loading, cleaning and feature matrix |
| `scikit-learn` | Encoding, scaling, splitting, 8 of the 10 models, all metrics |
| `imbalanced-learn` | `SMOTE` oversampling |
| `xgboost` | `XGBClassifier` |
| `lightgbm` | `LGBMClassifier` (best model) |
| `matplotlib` / `seaborn` | EDA grid, ROC curves, confusion matrix, threshold plot |
| `tqdm` | Training progress bar |
| `datasets` | Hugging Face loading attempt (optional) |

---

## Honest Limitations

This is a **benchmark and analysis notebook**, not a deployed fraud system:

- **Low recall at the default threshold.** LightGBM catches 60 of 185 test frauds (recall 0.32) at 0.5. Better recall needs a lower threshold, and that costs precision.
- **Accuracy is inflated by class imbalance.** The ~94% "approve everything" baseline means accuracy alone says little here. Use ROC-AUC, the per-class report and the threshold table.
- **Possible leakage through `PolicyNumber`.** The top feature is an identifier that correlates with `Year`. The 0.963 AUC has not been re-checked with ID columns (`PolicyNumber`, `RepNumber`) removed, so treat it as an upper bound.
- **Threshold tuned on the test set.** The sweep ran on the same 3,084 claims used for reporting, so the 0.2 operating point is optimistic. It needs a separate validation split.
- **Single split, no cross-validation.** All numbers come from one `random_state=42` split. `cross_val_score` and `StratifiedKFold` are imported but not used.
- **Double imbalance correction.** Five models use `class_weight='balanced'` on top of SMOTE-balanced data. This partly explains Logistic Regression's 0.93 recall at 0.13 precision.
- **Only SMOTE is applied.** `ADASYN`, `SMOTETomek` and `RandomUnderSampler` are imported, but the notebook does not compare them.
- **The cost-benefit block is not meaningful.** The dataset has no claim-amount column, so the "average claim amount" falls back to the first numeric column (`WeekOfMonth`, mean 2.79). That makes the printed net benefit an artifact, not a business estimate.
- **Label encoding imposes an arbitrary order** on nominal categories, and the encoders are fit before the split.
- **Colab-first loading.** In the published run the Hugging Face datasets no longer existed and the public CSV URLs failed. The Kaggle upload is the path the reported results come from.
- **`predict_fraud()` fills missing fields with `0`** before scaling, which is out of range for fields like `Year`, so pass complete records for meaningful scores.
- The final interactive loop blocks on `input()`, so the notebook cannot run headless as-is.

---

## Roadmap

- [ ] Drop identifier columns (`PolicyNumber`, `RepNumber`) and re-run the benchmark to measure leakage
- [ ] Move SMOTE inside an `imblearn` `Pipeline` with stratified k-fold cross-validation
- [ ] Choose the decision threshold on a validation split, then report once on the test set
- [ ] Add PR-AUC / average precision, which is better suited than ROC-AUC to a 6% positive class
- [ ] Compare SMOTE, ADASYN, SMOTETomek and class weights alone (no oversampling)
- [ ] Replace the cost-benefit placeholder with explicit per-case cost assumptions
- [ ] One-hot or target encoding for nominal categoricals
- [ ] SHAP explanations for individual flagged claims
- [ ] Split the notebook into a reusable module with a non-interactive CLI

---

## License

MIT License — see [LICENSE](LICENSE).

---

*This project is a fraud-detection modelling study on a public dataset. Its numbers describe one test split and are meant to show method and trade-offs, not production performance.*
