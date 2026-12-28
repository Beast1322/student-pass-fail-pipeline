"""Project 2 - Student Pass/Fail Predictor (AI-239, Team Z)
Pipeline: SimpleImputer(mean) -> StandardScaler -> LogisticRegression
GridSearchCV (5-fold CV) tunes C. Held-out test set (20%) for final metrics.
Run: python train.py
"""
import json, pickle
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

FEATURES = ["attendance", "study_hours", "previous_marks"]

def main():
    df = pd.read_csv("data/students-300.csv")
    print(df.shape); print(df.isna().sum()); print(df["result"].value_counts())
    X, y = df[FEATURES], df["result"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y)

    pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="mean")),   # fill blanks with column mean
        ("scaler", StandardScaler()),                  # put features on same scale
        ("model", LogisticRegression(max_iter=1000)),
    ])
    grid = GridSearchCV(pipe, {"model__C": [0.01, 0.1, 1, 10, 100]},
                        cv=5, scoring="accuracy")
    grid.fit(X_train, y_train)
    print("Best C:", grid.best_params_, "CV accuracy:", round(grid.best_score_, 4))

    pred = grid.predict(X_test)
    metrics = {
        "best_C": grid.best_params_["model__C"],
        "cv_accuracy": round(float(grid.best_score_), 4),
        "test_accuracy": round(float(accuracy_score(y_test, pred)), 4),
        "precision": round(float(precision_score(y_test, pred)), 4),
        "recall": round(float(recall_score(y_test, pred)), 4),
        "f1": round(float(f1_score(y_test, pred)), 4),
        "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
        "train_size": int(len(X_train)), "test_size": int(len(X_test)),
    }
    print(json.dumps(metrics, indent=2))
    print(classification_report(y_test, pred, target_names=["Fail", "Pass"]))

    with open("model.pkl", "wb") as f:
        pickle.dump(grid.best_estimator_, f)
    with open("metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    # Export plain numbers so the web app can predict without sklearn (Vercel-friendly)
    est = grid.best_estimator_
    export = {
        "features": FEATURES,
        "imputer_means": est.named_steps["imputer"].statistics_.tolist(),
        "scaler_mean": est.named_steps["scaler"].mean_.tolist(),
        "scaler_scale": est.named_steps["scaler"].scale_.tolist(),
        "coef": est.named_steps["model"].coef_[0].tolist(),
        "intercept": float(est.named_steps["model"].intercept_[0]),
        "metrics": metrics,
    }
    with open("model.json", "w") as f:
        json.dump(export, f, indent=2)
    print("Saved model.pkl, model.json, metrics.json")

if __name__ == "__main__":
    main()
