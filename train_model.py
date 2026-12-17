from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

FEATURES = ["age_years", "height_cm", "weight_kg", "sex_code"]

def generate_synthetic_data(n=3000, seed=42):
    """Generate fictional values for demonstrating a regression workflow only."""
    rng = np.random.default_rng(seed)
    age = rng.integers(18, 90, n)
    height = rng.normal(168, 10, n).clip(140, 200)
    weight = rng.normal(72, 18, n).clip(35, 150)
    sex_code = rng.integers(0, 2, n)
    # A fabricated target equation; not a clinical formula or recommendation.
    target = 6.0 + 0.015 * (height - 160) + 0.008 * (weight - 65) - 0.004 * (age - 40)
    target += rng.normal(0, 0.35, n)
    target = target.clip(3.0, 10.0)
    return pd.DataFrame({
        "age_years": age, "height_cm": height.round(1),
        "weight_kg": weight.round(1), "sex_code": sex_code,
        "synthetic_target_l": target.round(2)
    })

def main():
    df = generate_synthetic_data()
    X, y = df[FEATURES], df["synthetic_target_l"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    model = RandomForestRegressor(n_estimators=300, min_samples_leaf=2, random_state=42)
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    rmse = mean_squared_error(y_test, pred) ** 0.5
    print(f"Synthetic holdout MAE: {mean_absolute_error(y_test, pred):.3f}")
    print(f"Synthetic holdout RMSE: {rmse:.3f}")
    print(f"Synthetic holdout R2: {r2_score(y_test, pred):.3f}")
    Path("models").mkdir(exist_ok=True)
    Path("data").mkdir(exist_ok=True)
    joblib.dump({"model": model, "features": FEATURES}, "models/demo_random_forest.joblib")
    df.to_csv("data/synthetic_training_data.csv", index=False)
    print("Saved synthetic dataset and model.")

if __name__ == "__main__":
    main()
