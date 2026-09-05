"""
Dharani-Mn | Phase 2: ML Model Training
=========================================
Model A -> Predicts Mn_grade_pct (spatial ore grade, from geology + remote sensing proxy)
Model B -> Predicts shortfall_pct (operational production shortfall)

Author: Dharani-Mn Team | MOIL SIH Hackathon
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error
import joblib

# -----------------------------------------------------------------------
# STEP 1: LOAD RAW DATA
# -----------------------------------------------------------------------
drillholes = pd.read_csv("drillhole_data.csv")
production = pd.read_csv("daily_production_logs.csv")

print(f"Drillhole records: {drillholes.shape}")
print(f"Production records: {production.shape}")

# -----------------------------------------------------------------------
# STEP 2: FEATURE ENGINEERING - SIMULATE SENTINEL-2 SPECTRAL INDICES
# -----------------------------------------------------------------------
np.random.seed(42)

n = len(drillholes)

drillholes["ferrous_mineral_index"] = (
    1.4 - 0.002 * drillholes["dist_from_reef_axis_m"]
    + 0.01 * drillholes["Fe2O3_pct"]
    + np.random.normal(0, 0.05, n)
).clip(0.5, 2.0)

drillholes["clay_alteration_index"] = (
    1.1 + 0.003 * drillholes["Fe2O3_pct"]
    - 0.0015 * drillholes["dist_from_reef_axis_m"]
    + np.random.normal(0, 0.04, n)
).clip(0.7, 1.8)

drillholes["ndvi_proxy"] = (
    0.15 + 0.0004 * drillholes["dist_from_reef_axis_m"]
    + np.random.normal(0, 0.03, n)
).clip(0.0, 0.6)

print(drillholes.head(5)) # for reviewing new columns 

# -----------------------------------------------------------------------
# STEP 3: MODEL A -- Mn GRADE PREDICTION (Spatial/Geological)
# -----------------------------------------------------------------------
feature_cols_A = [
    "SiO2_pct", "Fe2O3_pct", "dist_from_reef_axis_m",
    "ferrous_mineral_index", "clay_alteration_index", "ndvi_proxy",
    "soil_moisture_pct", "land_surface_temp_c"
]

drillholes_encoded = pd.get_dummies(drillholes, columns=['rock_type'], prefix="rock") # One-hot encode categorical rock types
rock_dummy_cols = [c for c in drillholes_encoded.columns if c.startswith("rock_")]
feature_cols_A += rock_dummy_cols

X_A = drillholes_encoded[feature_cols_A]
y_A = drillholes_encoded["Mn_grade_pct"]

X_A_train, X_A_test, y_A_train, y_A_test = train_test_split(X_A, y_A, test_size=0.2, random_state=42)

model_A = RandomForestRegressor(
    n_estimators=200,
    max_depth=8,
    min_samples_leaf=3,
    random_state=42,
    n_jobs=-1
)
model_A.fit(X_A_train, y_A_train)

y_A_pred = model_A.predict(X_A_test)
r2_A = r2_score(y_A_test, y_A_pred)
rmse_A = np.sqrt(mean_squared_error(y_A_test, y_A_pred))

print("\n=== MODEL A: Mn Grade Prediction ===")
print(f"R² Score : {r2_A:.4f}")
print(f"RMSE     : {rmse_A:.4f} %Mn")

importance_A = pd.Series(model_A.feature_importances_, index=feature_cols_A)
print("\nTop features driving Mn Grade:")
print(importance_A.sort_values(ascending=False).head(5))

# -----------------------------------------------------------------------
# STEP 4: MODEL B -- SHORTFALL PREDICTION (Operational)
# -----------------------------------------------------------------------
print(production.head(5)) # for reviewing production data

feature_cols_B = [
    "rainfall_mm", "equipment_failure_hours",
    "haul_cycle_time_min", "planned_tonnage", "blasting_delay_hours"
]

X_B = production[feature_cols_B]
y_B = production["shortfall_pct"]

X_B_train, X_B_test, y_B_train, y_B_test = train_test_split(X_B, y_B, test_size=0.2, random_state=42)

model_B = RandomForestRegressor(
    n_estimators=200,
    max_depth=6,
    min_samples_leaf=3,
    random_state=42,
    n_jobs=-1
)
model_B.fit(X_B_train, y_B_train)

y_B_pred = model_B.predict(X_B_test)
r2_B = r2_score(y_B_test, y_B_pred)
rmse_B = np.sqrt(mean_squared_error(y_B_test, y_B_pred))

print("\n=== MODEL B: Production Shortfall Prediction ===")
print(f"R² Score : {r2_B:.4f}")
print(f"RMSE     : {rmse_B:.4f} % shortfall")

importance_B = pd.Series(model_B.feature_importances_, index=feature_cols_B)
print("\nTop features driving Production Shortfall:")
print(importance_B.sort_values(ascending=False).head(5))

# -----------------------------------------------------------------------
# STEP 5: SAVE MODELS
# -----------------------------------------------------------------------
joblib.dump(model_A, "model_grade_predictor.pkl")
joblib.dump(model_B, "model_shortfall_predictor.pkl")

joblib.dump(feature_cols_A, "model_A_features.pkl")
joblib.dump(feature_cols_B, "model_B_features.pkl")

print("\n✅ Models saved: model_grade_predictor.pkl, model_shortfall_predictor.pkl")