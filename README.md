# Student Pass/Fail Predictor — AI-239 Project 2
Team Z: Zain Islam (2025-AI-388), Raja Ahmad Kamal (2025-AI-427), Zohaib Laeeq (2025-AI-414)
UET Lahore, Programming for AI (Fall 2026)

Predicts whether a student will Pass or Fail from attendance %, study hours/day,
and previous marks, with a pass probability.

## Approach
- Data: `data/students-300.csv` — 300 synthetic students (204 Pass / 96 Fail),
  18 missing values (9 attendance, 9 study_hours) kept on purpose to demo imputation.
- Split: 80/20 stratified train/test (240 train / 60 held-out test).
- Pipeline (scikit-learn): `SimpleImputer(mean) -> StandardScaler -> LogisticRegression`
- Tuning: `GridSearchCV`, 5-fold cross-validation, C in {0.01, 0.1, 1, 10, 100}. Best C = 10.
- The pipeline is one object, so preprocessing learned on train is applied
  identically to test and to new students — no data leakage.

## Results (held-out test, 60 students)
| Metric | Value |
|---|---|
| CV accuracy (train) | 0.8458 |
| Test accuracy | 0.8667 |
| Precision | 0.8837 |
| Recall | 0.9268 |
| F1 | 0.9048 |

Confusion matrix [[TN=14, FP=5], [FN=3, TP=38]] — of 19 real Fails it caught 14;
of 41 real Passes it caught 38.

## Run
```bash
pip install -r requirements-train.txt
python train.py     # retrains, writes model.pkl / model.json / metrics.json
python app.py       # http://127.0.0.1:5000
```
Web app inputs: attendance, study hours, previous marks -> Pass/Fail + probability.
`app.py` predicts from `model.json` (exported imputer/scaler/coefficients) using
only Flask + math, so it deploys light on Vercel (`api/index.py` + `vercel.json`).

## Files
- `train.py` — training, GridSearchCV, evaluation, model export
- `app.py` — Flask web UI + `/predict` JSON endpoint
- `data/students-300.csv` — dataset
- `model.pkl` / `model.json` / `metrics.json` — trained model + results
