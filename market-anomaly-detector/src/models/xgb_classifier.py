"""
xgb_classifier.py
-----------------
XGBoost classifier for predicting high-risk market periods.
Uses engineered technical indicators as features.
All experiments logged to MLflow.
"""

import os
import sys
import joblib
import numpy as np
import mlflow
import mlflow.sklearn
import shap
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score,
    classification_report, RocCurveDisplay, ConfusionMatrixDisplay
)
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
import xgboost as xgb

sys.path.append(os.path.join(os.path.dirname(__file__), "../.."))

from src.data.fetch_data import load_sp500
from src.data.preprocess import full_preprocess_pipeline, split_by_date
from src.features.technical_indicators import build_all_features

MODELS_DIR = os.path.join(os.path.dirname(__file__), "../../models")
PLOTS_DIR  = os.path.join(os.path.dirname(__file__), "../../plots")
RANDOM_STATE = 42

# Features to drop from X (labels, raw prices, identifiers)
DROP_COLS = ["at_risk", "log_return", "simple_return", "price"]


def get_feature_cols(df):
    return [c for c in df.columns if c not in DROP_COLS]


def train_xgb(X_train, y_train, X_val, y_val, params: dict = None):
    """Train XGBoost with time-series cross-validation."""
    if params is None:
        params = {
            "n_estimators":     300,
            "max_depth":        5,
            "learning_rate":    0.05,
            "subsample":        0.8,
            "colsample_bytree": 0.8,
            "min_child_weight": 3,
            "scale_pos_weight": 3,   # Handle class imbalance
            "random_state":     RANDOM_STATE,
            "eval_metric":      "logloss",
            "verbosity":        0,
        }

    model = xgb.XGBClassifier(**params)

    # Time-series cross-validation (no shuffling)
    tscv = TimeSeriesSplit(n_splits=5)
    cv_scores = cross_val_score(model, X_train, y_train, cv=tscv, scoring="roc_auc")
    print(f"  CV AUC: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    model.fit(X_train, y_train,
              eval_set=[(X_val, y_val)],
              verbose=False)
    return model, cv_scores.mean()


def evaluate_model(model, X_test, y_test, feature_names: list):
    """Full evaluation suite."""
    os.makedirs(PLOTS_DIR, exist_ok=True)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    f1  = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)

    print(f"\n{'='*55}")
    print(f"  XGBoost Classifier Results")
    print(f"{'='*55}")
    print(f"  Accuracy : {acc:.4f}")
    print(f"  F1 Score : {f1:.4f}")
    print(f"  ROC-AUC  : {auc:.4f}")
    print(f"\n{classification_report(y_test, y_pred, target_names=['Stable', 'High Risk'])}")

    # ROC curve
    fig, ax = plt.subplots(figsize=(7, 5))
    RocCurveDisplay.from_predictions(y_test, y_prob, ax=ax, name="XGBoost")
    ax.plot([0, 1], [0, 1], "k--")
    ax.set_title("ROC Curve — Market Risk Classifier")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "xgb_roc_curve.png"), dpi=150)
    plt.close()

    # Confusion matrix
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(
        y_test, y_pred,
        display_labels=["Stable", "High Risk"],
        cmap="Blues", ax=ax
    )
    ax.set_title("Confusion Matrix — XGBoost")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "xgb_confusion_matrix.png"), dpi=150)
    plt.close()

    # SHAP
    print("\n🔍 Computing SHAP values...")
    explainer   = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)

    plt.figure(figsize=(10, 7))
    shap.summary_plot(shap_values, X_test, feature_names=feature_names, show=False)
    plt.title("SHAP Feature Importance — Market Risk Classifier")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "xgb_shap_summary.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"✅ Plots saved to {PLOTS_DIR}/")

    return acc, f1, auc


def run_training():
    """Full XGBoost training pipeline."""
    os.makedirs(MODELS_DIR, exist_ok=True)

    print("📥 Loading and preparing data...")
    df_raw      = load_sp500()
    df_processed = full_preprocess_pipeline(df_raw)
    df_featured  = build_all_features(df_processed)

    feature_cols = get_feature_cols(df_featured)
    X = df_featured[feature_cols]
    y = df_featured["at_risk"]

    train, val, test = split_by_date(df_featured)

    X_train, y_train = train[feature_cols], train["at_risk"]
    X_val,   y_val   = val[feature_cols],   val["at_risk"]
    X_test,  y_test  = test[feature_cols],  test["at_risk"]

    # Save feature names
    joblib.dump(feature_cols, os.path.join(MODELS_DIR, "xgb_feature_names.joblib"))

    mlflow.set_experiment("market-anomaly-xgboost")

    with mlflow.start_run(run_name="xgboost_baseline"):
        print("\n🚀 Training XGBoost classifier...")
        model, cv_auc = train_xgb(X_train, y_train, X_val, y_val)

        acc, f1, auc = evaluate_model(model, X_test, y_test, feature_cols)

        mlflow.log_params(model.get_params())
        mlflow.log_metrics({
            "cv_roc_auc": cv_auc,
            "test_accuracy": acc,
            "test_f1": f1,
            "test_roc_auc": auc
        })
        mlflow.sklearn.log_model(model, "xgboost_classifier")

    joblib.dump(model, os.path.join(MODELS_DIR, "xgboost.joblib"))
    print(f"\n✅ Model saved to {MODELS_DIR}/xgboost.joblib")


if __name__ == "__main__":
    run_training()
