import json
import numpy as np
import pandas as pd
import joblib
from datetime import datetime

from sklearn.model_selection import train_test_split, KFold, cross_val_score, GridSearchCV
from sklearn.metrics import mean_squared_error
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import Pipeline

from preprocess import preprocess_data
from evaluate import evaluate


# Load processed data (raw scaled features, no poly)
X, y = preprocess_data("data/50_Startups.csv")

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

kf = KFold(n_splits=5, shuffle=True, random_state=42)

# ── Model definitions + hyperparameter grids ─────────────────────────────────

search_spaces = {
    "Linear Regression": {
        "estimator": Pipeline([
            ("poly", PolynomialFeatures(include_bias=False)),
            ("model", LinearRegression())
        ]),
        "param_grid": {
            "poly__degree": [1, 2, 3]
        }
    },
    "Ridge": {
        "estimator": Pipeline([
            ("poly", PolynomialFeatures(include_bias=False)),
            ("model", Ridge())
        ]),
        "param_grid": {
            "poly__degree": [1, 2, 3],
            "model__alpha": [0.01, 0.1, 1.0, 10.0, 100.0]
        }
    },
    "Random Forest": {
        "estimator": RandomForestRegressor(random_state=42),
        "param_grid": {
            "n_estimators": [100, 200, 300],
            "max_depth": [None, 3, 5, 10],
            "min_samples_leaf": [1, 2, 4]
        }
    },
    "SVR": {
        "estimator": SVR(),
        "param_grid": {
            "kernel": ["rbf", "linear"],
            "C": [0.1, 1.0, 10.0, 100.0],
            "epsilon": [0.01, 0.1, 1.0]
        }
    }
}

# ── GridSearchCV for each model ───────────────────────────────────────────────

results = []
best_estimators = {}

for name, config in search_spaces.items():
    print(f"Tuning {name}...")

    grid = GridSearchCV(
        estimator=config["estimator"],
        param_grid=config["param_grid"],
        scoring="neg_mean_squared_error",
        cv=kf,
        n_jobs=-1
    )
    grid.fit(X_train, y_train)

    best_model = grid.best_estimator_
    best_estimators[name] = best_model

    preds = best_model.predict(X_test)
    metrics = evaluate(y_test, preds)

    train_rmse = np.sqrt(mean_squared_error(y_train, best_model.predict(X_train)))
    cv_rmse    = np.sqrt(-grid.best_score_)
    overfit_gap = cv_rmse - train_rmse

    results.append([
        name,
        metrics["RMSE"], metrics["MAE"], metrics["R2"],
        round(train_rmse, 2), round(cv_rmse, 2), round(overfit_gap, 2),
        grid.best_params_
    ])
    print(f"  Best params : {grid.best_params_}")
    print(f"  CV-RMSE     : {cv_rmse:,.2f}")
    print(f"  Train-RMSE  : {train_rmse:,.2f}")
    print(f"  Overfit Gap : {overfit_gap:,.2f}  {'<-- possible overfit' if overfit_gap > 5000 else ''}")
    print()

# ── Results table ─────────────────────────────────────────────────────────────

results_df = pd.DataFrame(
    results,
    columns=["Model", "RMSE", "MAE", "R2", "Train_RMSE", "CV_RMSE", "Overfit_Gap", "Best_Params"]
)
print(results_df[["Model", "RMSE", "MAE", "R2", "Train_RMSE", "CV_RMSE", "Overfit_Gap"]].to_string())
print("\n[INFO] Overfit_Gap = CV_RMSE - Train_RMSE. Large positive gap = overfitting.")

# ── Select best model (lowest CV-RMSE) ───────────────────────────────────────

best_model_name = results_df.loc[results_df["CV_RMSE"].idxmin(), "Model"]
print("\n[OK] Best Model:", best_model_name)
print("     Best Params:", results_df.loc[results_df["CV_RMSE"].idxmin(), "Best_Params"])

best_row  = results_df[results_df["Model"] == best_model_name].iloc[0]
best_model = best_estimators[best_model_name]

# Retrain best model on full dataset
best_model.fit(X, y)

# Save
joblib.dump(best_model, "models/best_model.pkl")

model_info = {
    "best_model": best_model_name,
    "best_params": best_row["Best_Params"],
    "RMSE": round(best_row["RMSE"], 4),
    "MAE": round(best_row["MAE"], 4),
    "R2": round(best_row["R2"], 4),
    "Train_RMSE": round(best_row["Train_RMSE"], 4),
    "CV_RMSE": round(best_row["CV_RMSE"], 4),
    "Overfit_Gap": round(best_row["Overfit_Gap"], 4),
    "trained_on": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
}
with open("models/model_info.json", "w") as f:
    json.dump(model_info, f, indent=4)

print("[OK] Model info saved to models/model_info.json")
