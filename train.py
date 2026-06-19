"""
train.py — California Housing Price Prediction
End-to-end training script: loads data, engineers features,
tunes RF + LightGBM, builds a stacking ensemble, and saves the model.
"""

import os
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.ensemble import RandomForestRegressor, StackingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.inspection import permutation_importance
from lightgbm import LGBMRegressor

# ── Paths ────────────────────────────────────────────────────────────────────
DATA_PATH  = os.path.join("data", "housing.csv")
MODEL_PATH = os.path.join("models", "best_model.pkl")


# ── 1. Load & Clean ──────────────────────────────────────────────────────────
def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.dropna(inplace=True)
    return df


# ── 2. Feature Engineering ───────────────────────────────────────────────────
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    log_cols = ["population", "total_rooms", "households",
                "total_bedrooms", "median_income"]
    for col in log_cols:
        df[col] = np.log(df[col] + 1)

    dummies = pd.get_dummies(df["ocean_proximity"], dtype=int)
    df = pd.concat([df.drop("ocean_proximity", axis=1), dummies], axis=1)

    df["bedroom_ratio"]   = df["total_bedrooms"] / df["total_rooms"]
    df["household_rooms"] = df["total_rooms"]     / df["households"]
    return df


# ── 3. Train ─────────────────────────────────────────────────────────────────
def train(data_path: str = DATA_PATH, model_path: str = MODEL_PATH):
    print("Loading data...")
    data = load_data(data_path)

    x = data.drop("median_house_value", axis=1)
    y = data["median_house_value"]

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42
    )

    train_data = engineer_features(pd.concat([x_train, y_train], axis=1))
    test_data  = engineer_features(pd.concat([x_test,  y_test],  axis=1))

    x_train = train_data.drop("median_house_value", axis=1)
    y_train = train_data["median_house_value"]
    x_test  = test_data.drop("median_house_value",  axis=1)
    y_test  = test_data["median_house_value"]

    # Align columns (one-hot may differ between splits)
    x_train, x_test = x_train.align(x_test, join="left", axis=1, fill_value=0)

    # — Random Forest ————————————————————————————————————————————————————————
    print("\nTuning Random Forest...")
    rf_search = RandomizedSearchCV(
        RandomForestRegressor(),
        param_distributions={
            "n_estimators":    [80, 200, 300],
            "max_depth":       [None, 8, 16],
            "min_samples_split": [2, 4],
        },
        n_iter=10, cv=3, n_jobs=-1, random_state=42,
    )
    rf_search.fit(x_train, y_train)
    best_rf = rf_search.best_estimator_
    print(f"  Best RF R²: {best_rf.score(x_test, y_test):.4f}")

    # — LightGBM ─────────────────────────────────────────────────────────────
    print("\nTuning LightGBM...")
    lgb_search = RandomizedSearchCV(
        LGBMRegressor(random_state=42),
        param_distributions={
            "n_estimators":      [100, 200, 300, 500],
            "learning_rate":     [0.01, 0.05, 0.1, 0.2],
            "num_leaves":        [15, 31, 63, 127],
            "max_depth":         [-1, 5, 10, 20],
            "min_child_samples": [10, 20, 30],
            "subsample":         [0.7, 0.8, 0.9, 1.0],
            "colsample_bytree":  [0.7, 0.8, 0.9, 1.0],
        },
        n_iter=15, cv=3, n_jobs=-1, random_state=42, scoring="r2",
    )
    lgb_search.fit(x_train, y_train)
    best_lgb = lgb_search.best_estimator_
    lgb_preds = best_lgb.predict(x_test)
    print(f"  Best LGB R²:   {r2_score(y_test, lgb_preds):.4f}")
    print(f"  Best LGB RMSE: {np.sqrt(mean_squared_error(y_test, lgb_preds)):.2f}")

    # — Stacking Ensemble ────────────────────────────────────────────────────
    print("\nFitting Stacking Ensemble...")
    stack = StackingRegressor(
        estimators=[("rf", best_rf), ("lgbm", best_lgb)],
        final_estimator=Ridge(alpha=1.0),
        cv=3, n_jobs=-1,
    )
    stack.fit(x_train, y_train)
    stack_preds = stack.predict(x_test)
    rmse = np.sqrt(mean_squared_error(y_test, stack_preds))
    r2   = r2_score(y_test, stack_preds)
    print(f"\n{'='*40}")
    print(f"  Stacking Ensemble — RMSE: {rmse:.2f}")
    print(f"  Stacking Ensemble — R²:   {r2:.4f}")
    print(f"{'='*40}")

    # — Feature Importance ───────────────────────────────────────────────────
    print("\nComputing permutation importance...")
    result = permutation_importance(
        stack, x_test, y_test, n_repeats=10, random_state=42, n_jobs=-1
    )
    feat_df = pd.DataFrame({
        "feature":    x_test.columns,
        "importance": result.importances_mean,
    }).sort_values("importance", ascending=False)
    print(feat_df.to_string(index=False))

    # — Save Model ───────────────────────────────────────────────────────────
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    joblib.dump(stack, model_path)
    print(f"\nModel saved → {model_path}")


if __name__ == "__main__":
    train()
