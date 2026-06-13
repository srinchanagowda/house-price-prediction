"""
train_model.py
--------------
Trains an XGBoost regressor on the synthetic house price dataset.
Outputs:
  - model.pkl        : trained pipeline (scaler + XGBoost)
  - feature_names.pkl: ordered list of feature columns
  - reports/metrics.json: evaluation metrics
"""

import json
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")

# ── Paths ──────────────────────────────────────────────────────────────────────
DATA_PATH    = Path("data/house_prices.csv")
MODEL_PATH   = Path("model.pkl")
FEATURE_PATH = Path("feature_names.pkl")
REPORT_DIR   = Path("reports")

FEATURE_COLS = [
    "sqft", "num_bedrooms", "num_bathrooms", "garage_spaces", "floors",
    "has_pool", "has_basement", "house_age", "years_since_reno",
    "dist_to_center", "dist_to_school", "dist_to_hospital",
    "air_quality", "noise_level", "green_space_pct",
    "neighborhood_rating", "crime_rate", "school_rating", "walkability_score",
]
TARGET_COL = "price"


def load_data(path: Path) -> tuple[pd.DataFrame, pd.Series]:
    """Load CSV and split into features / target."""
    df = pd.read_csv(path)
    X = df[FEATURE_COLS]
    y = df[TARGET_COL]
    print(f"📂 Loaded {len(df):,} records from '{path}'")
    return X, y


def build_pipeline() -> Pipeline:
    """
    Build a sklearn Pipeline:
      StandardScaler → XGBoostRegressor

    XGBoost hyperparameters chosen after grid-search intuition:
    - n_estimators=800     : enough trees without overfitting (validated via CV)
    - learning_rate=0.05   : slow learning → better generalisation
    - max_depth=6          : shallow enough to avoid overfit on 5k rows
    - subsample=0.8        : row sampling for variance reduction
    - colsample_bytree=0.8 : feature sampling per tree
    - reg_alpha=0.1        : L1 regularisation (sparse feature selection)
    - reg_lambda=1.0       : L2 regularisation (weight shrinkage)
    """
    xgb = XGBRegressor(
        n_estimators=800,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=42,
        n_jobs=-1,
        verbosity=0,
    )
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model",  xgb),
    ])
    return pipeline


def evaluate(pipeline: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    """Compute hold-out evaluation metrics."""
    y_pred = pipeline.predict(X_test)
    r2   = r2_score(y_test, y_pred)
    mae  = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100
    return {
        "r2_score": round(r2, 4),
        "mae":      round(mae, 2),
        "rmse":     round(rmse, 2),
        "mape_pct": round(mape, 2),
    }


def cross_validate(pipeline: Pipeline, X: pd.DataFrame, y: pd.Series) -> dict:
    """5-fold CV R² to confirm generalisation."""
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(pipeline, X, y, cv=kf, scoring="r2", n_jobs=-1)
    return {
        "cv_r2_mean": round(cv_scores.mean(), 4),
        "cv_r2_std":  round(cv_scores.std(),  4),
    }


def get_feature_importances(pipeline: Pipeline) -> dict:
    """Extract top-10 feature importances from XGBoost."""
    importances = pipeline.named_steps["model"].feature_importances_
    fi = dict(zip(FEATURE_COLS, importances.tolist()))
    top10 = dict(sorted(fi.items(), key=lambda x: x[1], reverse=True)[:10])
    return top10


def main():
    print("\n" + "="*60)
    print("  🏠 House Price Prediction — Model Training")
    print("="*60 + "\n")

    # 1. Load data
    X, y = load_data(DATA_PATH)

    # 2. Train / test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"🔀 Train: {len(X_train):,} | Test: {len(X_test):,}")

    # 3. Build & train
    print("\n⚙️  Training XGBoost pipeline …")
    pipeline = build_pipeline()
    t0 = time.time()
    pipeline.fit(X_train, y_train)
    elapsed = time.time() - t0
    print(f"   Done in {elapsed:.1f}s")

    # 4. Evaluate
    metrics = evaluate(pipeline, X_test, y_test)
    print("\n📊 Hold-out Metrics:")
    print(f"   R² Score : {metrics['r2_score']:.4f}")
    print(f"   MAE      : ${metrics['mae']:,.0f}")
    print(f"   RMSE     : ${metrics['rmse']:,.0f}")
    print(f"   MAPE     : {metrics['mape_pct']:.2f}%")

    # 5. Cross-validation
    print("\n🔁 5-Fold Cross-Validation …")
    cv = cross_validate(pipeline, X, y)
    print(f"   CV R² Mean : {cv['cv_r2_mean']:.4f} ± {cv['cv_r2_std']:.4f}")

    # 6. Feature importances
    top10 = get_feature_importances(pipeline)
    print("\n🌟 Top-10 Feature Importances:")
    for feat, score in top10.items():
        bar = "█" * int(score * 200)
        print(f"   {feat:<22} {score:.4f}  {bar}")

    # 7. Save artifacts
    REPORT_DIR.mkdir(exist_ok=True)
    joblib.dump(pipeline,     MODEL_PATH)
    joblib.dump(FEATURE_COLS, FEATURE_PATH)

    report = {
        "hold_out_metrics":    metrics,
        "cross_validation":    cv,
        "top10_importances":   top10,
        "train_size":          len(X_train),
        "test_size":           len(X_test),
        "training_time_sec":   round(elapsed, 2),
    }
    with open(REPORT_DIR / "metrics.json", "w") as f:
        json.dump(report, f, indent=2)

    print(f"\n✅ Model saved   → {MODEL_PATH}")
    print(f"✅ Features saved→ {FEATURE_PATH}")
    print(f"✅ Metrics saved → {REPORT_DIR}/metrics.json")
    print("\n" + "="*60)

    if metrics["r2_score"] >= 0.90:
        print(f"  🎉 Excellent! R² = {metrics['r2_score']} — Portfolio-ready model.")
    else:
        print(f"  ⚠️  R² = {metrics['r2_score']} — Consider tuning hyperparameters.")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()
