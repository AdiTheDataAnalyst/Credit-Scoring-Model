# 💳 Credit Scoring Model — Predicting Creditworthiness

Machine learning project that predicts the probability that a borrower will experience serious delinquency (90+ days past due) within 2 years, and converts it into a **300–900 credit score** with risk bands.

**Dataset:** Give Me Some Credit (150,000 labelled borrowers, 101,503 test applicants, ~6.7% default rate)

## Results (validation set)

| Model | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| **Random Forest** (best) | 0.254 | 0.719 | 0.375 | **0.865** |
| Gradient Boosting (bonus) | 0.217 | 0.777 | 0.339 | 0.865 |
| Logistic Regression | 0.218 | 0.754 | 0.338 | 0.858 |
| Decision Tree (tuned) | 0.209 | 0.766 | 0.329 | 0.855 |

- Threshold 0.5 (balanced class weights). With the F1-optimal threshold (≈0.75) the Random Forest reaches **Precision 0.42 / Recall 0.49 / F1 0.45**.
- 3-fold cross-validated ROC-AUC: **0.864 ± 0.005**.
- Actual default rate falls cleanly across score bands: Very Poor ~52% → Poor ~20% → Fair ~6% → Good ~2.5% → Excellent ~0.9%.

## Project structure

```
Credit_Scoring_Project/
├── Credit_Scoring_Model.ipynb        # main notebook (20 steps, every cell explained, outputs included)
├── Credit_Scoring_Model_Report.html  # same notebook as a web page (opens in any browser)
├── credit_features.py                # CreditFeatureEngineer transformer (created by the notebook)
├── data/                             # cs-training.csv, cs-test.csv, sampleEntry.csv, Data_Dictionary.xls
├── models/credit_scoring_model.pkl   # saved pipeline + threshold + scoring settings
├── outputs/
│   ├── model_comparison.csv
│   ├── submission.csv                # Id, Probability (sampleEntry format)
│   └── test_credit_scores.csv        # Id, PD, CreditScore, RiskBand, Decision
└── requirements.txt
```

## How to run

```bash
pip install -r requirements.txt
jupyter notebook Credit_Scoring_Model.ipynb
```
Run all cells from top to bottom (≈2–3 minutes; faster on multi-core machines). Keep the `data/` folder next to the notebook.

## Loading the saved model elsewhere (e.g., Streamlit)

```python
import joblib
from credit_features import CreditFeatureEngineer   # must be importable for unpickling
saved = joblib.load('models/credit_scoring_model.pkl')
proba = saved['pipeline'].predict_proba(applicant_df)[:, 1]
```
