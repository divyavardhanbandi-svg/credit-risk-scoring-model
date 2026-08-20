# Credit Risk Scoring Model

A simple, end-to-end machine learning project that predicts whether a loan
applicant is **Low Risk** or **High Risk** (likely to default), and produces
a FICO-style credit score (300–850).

## Project Structure

```
credit_risk_scoring/
├── data/
│   ├── generate_data.py     # Creates a synthetic credit dataset (swap for real data)
│   └── credit_data.csv      # Generated dataset (created after running the script)
├── src/
│   ├── train_model.py       # Preprocessing, training, evaluation, model saving
│   └── predict.py           # Load saved model and score new applicants
├── models/
│   └── credit_risk_model.pkl  # Saved best model (created after training)
├── reports/                 # Metrics, confusion matrices, ROC curve, feature importance
├── requirements.txt
└── README.md
```

## Features Used

| Feature | Description |
|---|---|
| age | Applicant's age |
| annual_income | Annual income (USD) |
| employment_years | Years in current employment |
| loan_amount | Requested loan amount |
| loan_term_months | Loan repayment term |
| credit_history_length | Years of credit history |
| num_existing_loans | Number of currently active loans |
| num_late_payments | Number of past late payments |
| debt_to_income_ratio | Total debt / income |
| savings_balance | Current savings balance |
| home_ownership | OWN / RENT / MORTGAGE |
| loan_purpose | CAR / EDUCATION / HOME_IMPROVEMENT / MEDICAL / BUSINESS / OTHER |

**Target:** `default` (1 = High Risk / likely default, 0 = Low Risk)

## How to Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Generate the dataset (or replace data/credit_data.csv with real data)
python data/generate_data.py

# 3. Train and evaluate models (Logistic Regression + Random Forest)
python src/train_model.py

# 4. Score new applicants using the saved model
python src/predict.py
```

## Model Pipeline

1. **Preprocessing** — `StandardScaler` on numeric features, `OneHotEncoder`
   on categorical features, combined via `ColumnTransformer`.
2. **Models trained** — Logistic Regression and Random Forest, both with
   `class_weight="balanced"`.
3. **Evaluation** — Accuracy, Precision, Recall, F1-score, ROC-AUC,
   confusion matrix, and ROC curve comparison.
4. **Model selection** — Best model chosen by ROC-AUC and saved to
   `models/credit_risk_model.pkl` as a single scikit-learn `Pipeline`
   (preprocessing + classifier together, so it can be loaded and used
   directly on raw applicant data).

## Sample Results (synthetic data)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.785 | 0.810 | 0.747 | 0.777 | **0.856** |
| Random Forest | 0.763 | 0.792 | 0.715 | 0.751 | 0.837 |

## Using the Model

```python
from src.predict import load_model, score_applicant

model = load_model()
result = score_applicant(model, {
    "age": 35, "annual_income": 60000, "employment_years": 8,
    "loan_amount": 15000, "loan_term_months": 36,
    "credit_history_length": 10, "num_existing_loans": 1,
    "num_late_payments": 0, "debt_to_income_ratio": 0.25,
    "savings_balance": 8000, "home_ownership": "MORTGAGE",
    "loan_purpose": "CAR",
})
print(result)
# {'predicted_class': 'Low Risk', 'probability_of_default': 0.08,
#  'credit_score': 787, 'risk_band': 'Excellent'}
```

## Next Steps / Extensions

- Replace synthetic data with a real dataset (e.g. German Credit Data,
  LendingClub, or your own bank's applicant data).
- Add hyperparameter tuning (`GridSearchCV` / `Optuna`).
- Add SHAP explainability for individual predictions.
- Wrap `predict.py` in a REST API (FastAPI/Flask) for real-time scoring.
- Deploy with MLOps tooling (MLflow for tracking, Docker + CI/CD for
  deployment) — a natural extension into an MLOps-focused capstone.
