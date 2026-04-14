"""
hyperparameter_opt.py
---------------------
Hyperparameter optimisation for XGBoost market risk classifier.
Implements Genetic Algorithm (thesis) and Optuna (TPE) — time-series aware.
"""

import os
import sys
import random
import time
import joblib
import numpy as np
import mlflow
import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

from sklearn.model_selection import TimeSeriesSplit, cross_val_score
import xgboost as xgb

sys.path.append(os.path.join(os.path.dirname(__file__), "../.."))

from src.data.fetch_data import load_sp500
from src.data.preprocess import full_preprocess_pipeline, split_by_date
from src.features.technical_indicators import build_all_features

MODELS_DIR   = os.path.join(os.path.dirname(__file__), "../../models")
RANDOM_STATE = 42
DROP_COLS    = ["at_risk", "log_return", "simple_return", "price"]

PARAM_SPACE = {
    "n_estimators":     [100, 150, 200, 300, 400],
    "max_depth":        [3, 4, 5, 6, 7],
    "learning_rate":    [0.01, 0.03, 0.05, 0.1, 0.15],
    "subsample":        [0.6, 0.7, 0.8, 0.9, 1.0],
    "colsample_bytree": [0.5, 0.6, 0.7, 0.8, 0.9],
    "min_child_weight": [1, 3, 5, 7, 10],
    "scale_pos_weight": [1, 2, 3, 4, 5],
}


def get_data():
    df_raw       = load_sp500()
    df_processed = full_preprocess_pipeline(df_raw)
    df_featured  = build_all_features(df_processed)
    train, val, _ = split_by_date(df_featured)
    df_train     = pd.concat([train, val])
    feature_cols = [c for c in df_train.columns if c not in DROP_COLS]
    X = df_train[feature_cols]
    y = df_train["at_risk"]
    return X, y


def evaluate(params, X, y):
    model = xgb.XGBClassifier(**params, random_state=RANDOM_STATE,
                                eval_metric="logloss", verbosity=0)
    tscv  = TimeSeriesSplit(n_splits=5)
    scores = cross_val_score(model, X, y, cv=tscv, scoring="roc_auc")
    return scores.mean()


# ── Genetic Algorithm ──────────────────────────────────────────

def rand_individual():
    return {k: random.choice(v) for k, v in PARAM_SPACE.items()}

def crossover(p1, p2):
    keys  = list(p1.keys())
    point = random.randint(1, len(keys) - 1)
    return {k: p1[k] if i < point else p2[k] for i, k in enumerate(keys)}

def mutate(ind, rate=0.2):
    return {k: random.choice(PARAM_SPACE[k]) if random.random() < rate else v
            for k, v in ind.items()}


def genetic_algorithm(X, y, pop_size=10, generations=8, elite=2, mutation=0.2):
    print(f"\n🧬 Genetic Algorithm | pop={pop_size} | gen={generations}")
    pop  = [rand_individual() for _ in range(pop_size)]
    best_score, best_params = 0, None

    for gen in range(generations):
        scored = sorted([(ind, evaluate(ind, X, y)) for ind in pop],
                        key=lambda x: x[1], reverse=True)
        if scored[0][1] > best_score:
            best_score, best_params = scored[0][1], scored[0][0]
        print(f"  Gen {gen+1:02d}/{generations} | Best AUC: {scored[0][1]:.4f}")
        next_gen = [s[0] for s in scored[:elite]]
        while len(next_gen) < pop_size:
            p1, p2 = random.choice(scored[:5])[0], random.choice(scored[:5])[0]
            next_gen.append(mutate(crossover(p1, p2), mutation))
        pop = next_gen

    print(f"🏆 GA Best AUC: {best_score:.4f}")
    return best_params, best_score


# ── Optuna ────────────────────────────────────────────────────

def optuna_objective(trial, X, y):
    params = {
        "n_estimators":     trial.suggest_int("n_estimators", 100, 400),
        "max_depth":        trial.suggest_int("max_depth", 3, 7),
        "learning_rate":    trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
        "subsample":        trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 0.9),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
        "scale_pos_weight": trial.suggest_int("scale_pos_weight", 1, 5),
    }
    return evaluate(params, X, y)


def run_optimisation():
    import pandas as pd
    X, y = get_data()

    mlflow.set_experiment("market-hpo-comparison")

    # GA
    t0 = time.time()
    ga_params, ga_score = genetic_algorithm(X, y, pop_size=10, generations=8)
    ga_time = time.time() - t0

    # Optuna
    print(f"\n🔬 Optuna TPE | 50 trials")
    t0    = time.time()
    study = optuna.create_study(direction="maximize")
    study.optimize(lambda t: optuna_objective(t, X, y), n_trials=50)
    optuna_params, optuna_score = study.best_params, study.best_value
    optuna_time = time.time() - t0
    print(f"🏆 Optuna Best AUC: {optuna_score:.4f}")

    # Compare
    print("\n" + "="*52)
    print(f"  {'METHOD':<22} {'AUC':>10} {'TIME (s)':>12}")
    print("="*52)
    print(f"  {'Genetic Algorithm':<22} {ga_score:>10.4f} {ga_time:>12.1f}")
    print(f"  {'Optuna (TPE)':<22} {optuna_score:>10.4f} {optuna_time:>12.1f}")
    print("="*52)

    # Log & save best
    best_params = ga_params if ga_score >= optuna_score else optuna_params
    best_score  = max(ga_score, optuna_score)
    winner      = "Genetic Algorithm" if ga_score >= optuna_score else "Optuna (TPE)"
    print(f"\n🏆 Winner: {winner} (AUC: {best_score:.4f})")

    with mlflow.start_run(run_name="ga"):
        mlflow.log_metric("best_cv_auc", ga_score)
        mlflow.log_metric("time_s", ga_time)
        mlflow.log_params(ga_params)

    with mlflow.start_run(run_name="optuna_tpe"):
        mlflow.log_metric("best_cv_auc", optuna_score)
        mlflow.log_metric("time_s", optuna_time)
        mlflow.log_params(optuna_params)

    os.makedirs(MODELS_DIR, exist_ok=True)
    optimised = xgb.XGBClassifier(**best_params, random_state=RANDOM_STATE,
                                    eval_metric="logloss", verbosity=0)
    optimised.fit(X, y)
    joblib.dump(optimised, os.path.join(MODELS_DIR, "optimised_xgboost.joblib"))
    print(f"✅ Optimised model saved.")


if __name__ == "__main__":
    run_optimisation()
