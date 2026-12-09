"""Train, compare and save the best model. Run: python train.py"""
import json, os
import joblib
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import numpy as np
from data_gen import load, FEATURES, TARGET

OUT = os.path.join(os.path.dirname(__file__), "model")


def main():
    df = load()
    X, y = df[FEATURES], df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)

    candidates = {
        "Linear Regression": make_pipeline(StandardScaler(), LinearRegression()),
        "Random Forest": RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingRegressor(random_state=42),
    }
    results, best_name, best_r2, best_model = {}, None, -1e9, None
    for name, model in candidates.items():
        model.fit(X_tr, y_tr)
        pred = model.predict(X_te)
        r2 = r2_score(y_te, pred)
        results[name] = {
            "r2": round(float(r2), 4),
            "mae": round(float(mean_absolute_error(y_te, pred)), 2),
            "rmse": round(float(np.sqrt(mean_squared_error(y_te, pred))), 2),
        }
        print(f"{name:20s} R2={r2:.4f}  MAE={results[name]['mae']:.0f}")
        if r2 > best_r2:
            best_name, best_r2, best_model = name, r2, model

    os.makedirs(OUT, exist_ok=True)
    joblib.dump(best_model, os.path.join(OUT, "model.joblib"))
    meta = {"best_model": best_name, "results": results, "n_train": len(X_tr), "n_test": len(X_te),
            "features": FEATURES, "feature_ranges": {c: [float(X[c].min()), float(X[c].max())] for c in FEATURES}}
    if hasattr(best_model, "feature_importances_"):
        meta["importances"] = dict(zip(FEATURES, map(float, best_model.feature_importances_)))
    elif hasattr(best_model[-1], "coef_"):  # linear model on standardized inputs
        coefs = np.abs(best_model[-1].coef_)
        meta["importances"] = dict(zip(FEATURES, map(float, coefs / coefs.sum())))
    with open(os.path.join(OUT, "metrics.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"\nSaved best model: {best_name}")


if __name__ == "__main__":
    main()
