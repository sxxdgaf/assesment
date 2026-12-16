import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import xgboost as xgb
import joblib

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data"
MODELS = BASE / "models"
OUTPUTS = BASE / "outputs"

LEXINGTON = (36.99152, -84.99876)
FORT_WAYNE = (41.31561, -85.36206)

NUMERIC_FEATURES = [
    "distance", "weight", "market_index", "quote_signal",
    "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon",
    "lat_diff", "lon_diff", "distance_per_weight",
    "month", "day_of_week", "day_of_month", "is_weekend",
]
EQUIP_DUMMIES = ["equipment_Dry Van", "equipment_Flatbed", "equipment_Reefer"]
ALL_FEATURES = NUMERIC_FEATURES + EQUIP_DUMMIES


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    has_lat = {"pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"}.issubset(df.columns)
    if has_lat:
        df["lat_diff"] = df["delivery_lat"] - df["pickup_lat"]
        df["lon_diff"] = df["delivery_lon"] - df["pickup_lon"]
    else:
        df["pickup_lat"] = 0.0
        df["pickup_lon"] = 0.0
        df["delivery_lat"] = 0.0
        df["delivery_lon"] = 0.0
        df["lat_diff"] = 0.0
        df["lon_diff"] = 0.0
    df["distance_per_weight"] = df["distance"] / (df["weight"] + 1.0)
    df["month"] = df["date"].dt.month
    df["day_of_week"] = df["date"].dt.dayofweek
    df["day_of_month"] = df["date"].dt.day
    df["is_weekend"] = (df["date"].dt.dayofweek >= 5).astype(int)
    equip = pd.get_dummies(df["equipment"], prefix="equipment")
    for d in EQUIP_DUMMIES:
        if d not in equip.columns:
            equip[d] = 0
    df = pd.concat([df, equip[EQUIP_DUMMIES]], axis=1)
    return df


def main():
    MODELS.mkdir(parents=True, exist_ok=True)
    OUTPUTS.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(DATA / "train_test.csv")
    val = pd.read_csv(DATA / "validation.csv")
    dec = pd.read_csv(DATA / "december_chart_inputs.csv")

    train = add_features(train)
    val = add_features(val)
    dec = add_features(dec)

    # Impute missing values using training medians; add missing columns for dec
    for col in ["weight", "market_index", "quote_signal"]:
        med = train[col].median() if col in train.columns else 0.0
        for dfx in (train, val, dec):
            if col not in dfx.columns:
                dfx[col] = med
            else:
                dfx[col] = dfx[col].fillna(med)

    # Real coordinates for the fixed December lane (observed in training data)
    dec["pickup_lat"] = LEXINGTON[0]
    dec["pickup_lon"] = LEXINGTON[1]
    dec["delivery_lat"] = FORT_WAYNE[0]
    dec["delivery_lon"] = FORT_WAYNE[1]
    dec["lat_diff"] = dec["delivery_lat"] - dec["pickup_lat"]
    dec["lon_diff"] = dec["delivery_lon"] - dec["pickup_lon"]

    X_train = train[ALL_FEATURES]
    y_train = np.log1p(train["posted_rate"])

    # --- Development evaluation: random 85/15 split ---
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train, test_size=0.15, random_state=42
    )

    model = xgb.XGBRegressor(
        n_estimators=600,
        max_depth=8,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        min_child_weight=5,
        reg_alpha=1.0,
        reg_lambda=2.0,
        random_state=42,
        n_jobs=-1,
        tree_method="hist",
    )
    model.fit(X_tr, y_tr)

    val_pred = np.expm1(model.predict(X_val))
    y_val_true = np.expm1(y_val)
    mae = mean_absolute_error(y_val_true, val_pred)
    rmse = np.sqrt(mean_squared_error(y_val_true, val_pred))
    r2 = r2_score(y_val_true, val_pred)
    print(f"Random hold-out (85/15): MAE={mae:.2f} RMSE={rmse:.2f} R2={r2:.4f}")

    # --- Chronological hold-out: train Jan-Aug, test Sep-Oct 2025 ---
    train["date_dt"] = pd.to_datetime(train["date"])
    chrono_tr = train[train["date_dt"] < "2025-09-01"]
    chrono_te = train[train["date_dt"] >= "2025-09-01"]
    X_ct = chrono_tr[ALL_FEATURES]
    y_ct = np.log1p(chrono_tr["posted_rate"])
    X_ce = chrono_te[ALL_FEATURES]
    y_ce = np.expm1(np.log1p(chrono_te["posted_rate"]))

    chrono_model = xgb.XGBRegressor(
        n_estimators=600,
        max_depth=8,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        min_child_weight=5,
        reg_alpha=1.0,
        reg_lambda=2.0,
        random_state=42,
        n_jobs=-1,
        tree_method="hist",
    )
    chrono_model.fit(X_ct, y_ct)
    chrono_pred = np.expm1(chrono_model.predict(X_ce))
    c_mae = mean_absolute_error(y_ce, chrono_pred)
    c_rmse = np.sqrt(mean_squared_error(y_ce, chrono_pred))
    c_r2 = r2_score(y_ce, chrono_pred)
    print(f"Chronological hold-out (Jan-Aug train / Sep-Oct test): MAE={c_mae:.2f} RMSE={c_rmse:.2f} R2={c_r2:.4f}")

    # Refit on full training data for final predictions
    model.fit(X_train, y_train)

    # Validation predictions (12,000 loads)
    val_pred = np.expm1(model.predict(val[ALL_FEATURES]))
    val_pred = np.clip(val_pred, 1.0, None)
    preds = pd.DataFrame({
        "load_id": val["load_id"],
        "predicted_rate": val_pred
    })
    preds.to_csv(OUTPUTS / "validation_predictions.csv", index=False)
    print(f"Wrote {len(preds)} validation predictions to {OUTPUTS / 'validation_predictions.csv'}")

    # December predictions (31 fixed lane rows)
    dec_pred = np.expm1(model.predict(dec[ALL_FEATURES]))
    dec_pred = np.clip(dec_pred, 1.0, None)

    dec_out = dec.copy()
    dec_out["predicted_rate"] = dec_pred
    dec_out = dec_out[["pickup", "delivery", "distance", "equipment", "weight", "date", "predicted_rate"]]
    dec_out["date"] = dec_out["date"].astype(str)
    dec_out.to_csv(DATA / "december_chart_inputs.csv", index=False)
    print(f"Wrote {len(dec_out)} december predictions to {DATA / 'december_chart_inputs.csv'}")

    joblib.dump(model, MODELS / "model.joblib")
    joblib.dump(ALL_FEATURES, MODELS / "features.joblib")
    print(f"Saved {MODELS / 'model.joblib'} and {MODELS / 'features.joblib'}")


if __name__ == "__main__":
    main()
