# Loan Approval Prediction

Predict whether a loan application will be approved, using a scikit-learn / XGBoost pipeline and a Streamlit demo.

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://loan-approval-predictor-ali.streamlit.app/)

**🚀 Live demo:** [loan-approval-predictor-ali.streamlit.app](https://loan-approval-predictor-ali.streamlit.app/)

![Python](https://img.shields.io/badge/Python-3.14-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-orange)
![XGBoost](https://img.shields.io/badge/XGBoost-3.4-red)
![Streamlit](https://img.shields.io/badge/Streamlit-1.68-ff4b4b)

## Overview

This project walks through a complete tabular ML workflow:

1. Exploratory data analysis
2. Stratified train/test split **before** any fitting
3. Outlier handling on the training set only
4. Categorical encoding fitted on the training set only
5. SMOTE applied to the training set only
6. Comparison of Logistic Regression, Random Forest, XGBoost, and SVM
7. Export of the best model and a Streamlit app

The key design choice is **zero leakage**: the test set is never resampled, never filtered, and never used to fit an encoder or an outlier bound.

## App Preview

| Input form | Approved prediction |
|---|---|
| ![App overview](reports/figures/app_overview.png) | ![Approved prediction](reports/figures/app_approved.png) |

Try it live: **https://loan-approval-predictor-ali.streamlit.app/**

## Dataset

- **Source:** [Loan Approval Prediction on Kaggle](https://www.kaggle.com/datasets/architsharma01/loan-approval-prediction-dataset)
- **Rows:** 58,645
- **Columns:** 13 (12 features + `loan_status`)
- **Target:** `loan_status` — `1` = **rejected**, `0` = **approved**
- **Class balance:** ~14.2% rejected, ~85.8% approved

> The raw label is counterintuitive: approved applicants have lower interest rates, better loan grades, and lower loan-to-income ratios, which confirms that `1` means rejected. The app reports `P(approved) = P(class 0)`.

The CSV is included at `data/raw/loan_approval_prediction.csv` so the notebook runs out of the box.

## Project structure

```
loan-approval-predictor/
├── app/
│   └── app.py                     # Streamlit demo
├── data/
│   └── raw/
│       └── loan_approval_prediction.csv
├── models/
│   ├── encoders.pkl               # LabelEncoders fitted on the training set
│   └── xgb_model.pkl              # trained XGBoost classifier
├── notebooks/
│   └── loan_approval_prediction.ipynb
├── reports/
│   └── figures/                   # exported plots (optional)
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```

## Results

Metrics on the untouched 20% test set, after training-only SMOTE:

| Model | Accuracy | Recall (rejected) | F1 (rejected) |
|---|---:|---:|---:|
| **XGBoost** | **0.949** | **0.751** | **0.809** |
| Random Forest | 0.929 | 0.748 | 0.751 |
| Logistic Regression | 0.796 | 0.799 | 0.527 |
| SVM | 0.760 | 0.644 | 0.433 |

For the best model (XGBoost), the **approved** class (0) scores precision 0.96, recall 0.98, and F1 0.97. The **rejected** class (1) scores precision 0.88, recall 0.75, and F1 0.81.

> The test set keeps the real class imbalance, so accuracy alone is not enough. The table reports recall/F1 for the rejected class (raw label 1); the approved-class numbers are above.
>
> Earlier versions of this project reported ~96% F1 because SMOTE ran before the train/test split, so the test set contained synthetic rows. The numbers above come from the leakage-free pipeline.

## How to run

### 1. Clone and install

```bash
git clone https://github.com/AliMohamedHub/Loan_Approval_Predictor.git
cd Loan_Approval_Predictor
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

Tested with **Python 3.14.10** on Windows. The `>=` bounds in `requirements.txt` keep the project compatible with newer environments.

### 2. Run the app

```bash
streamlit run app/app.py
```

Then open the URL Streamlit prints (usually `http://localhost:8501`).

### 3. Retrain the model (optional)

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/loan_approval_prediction.ipynb
```

The notebook resolves the repo root whether it is launched from the repo root or from `notebooks/`, and writes `models/encoders.pkl` and `models/xgb_model.pkl`.

## Methodology notes

- **Split first:** `train_test_split(..., stratify=y)` runs before IQR bounds, encoders, or SMOTE.
- **Outliers:** IQR bounds are learned on `person_age` from the training set. Training rows outside the bounds are removed; test rows are clipped, never dropped.
- **Encoding:** one `LabelEncoder` per categorical column, fitted on the training set. Unseen test categories map to `-1`.
- **Leakage removal:** `loan_int_rate` is dropped because it is set after the approval decision.
- **Imbalance:** SMOTE is fitted on the training set only, so the test set reflects the real distribution.
- **Label encoding:** the raw target is `1 = rejected, 0 = approved`; the app reports `P(approved) = P(class 0)`.

## Limitations

- The model is trained on a single historical dataset and is not calibrated.
- The 0.5 probability cut-off is arbitrary; a real lender would tune it to the cost of false approvals vs. false rejections.
- This is an educational project, not a production credit-decision system.

## Team

This project was a collaboration between:

- Ali Mohamed
- Nour Ehab
- Safa Walid

## License

MIT — see [LICENSE](LICENSE).
