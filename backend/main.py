from fastapi import FastAPI
import numpy as np
import pandas as pd
import joblib
from schema import GradeInput, GradePrediction, PrescriptiveAction, PrescriptiveResponse, ShortfallInput, ShortfallPrediction

app = FastAPI(title="Dharani-Mn API", version="1.0")

model_grade = joblib.load("model_grade_predictor.pkl")
feature_cols_A = joblib.load("model_A_features.pkl")

model_shortfall = joblib.load("model_shortfall_predictor.pkl")
feature_cols_B = joblib.load("model_B_features.pkl")

@app.get("/")
def read_root():
    return {"status": "Dharani-Mn Backend is Live", "mine": "Dongri Buzurg"}

@app.post("/predict_grade", response_model=GradePrediction)
def predict_grade(input_data: GradeInput):
    # Step 1: Derived spectral indices — training formulas, minus noise term
    ferrous_mineral_index = np.clip(
        1.4 - 0.002 * input_data.dist_from_reef_axis_m + 0.01 * input_data.Fe2O3_pct,
        0.5, 2.0
    )
    clay_alteration_index = np.clip(
        1.1 + 0.003 * input_data.Fe2O3_pct - 0.0015 * input_data.dist_from_reef_axis_m,
        0.7, 1.8
    )
    ndvi_proxy = np.clip(
        0.15 + 0.0004 * input_data.dist_from_reef_axis_m,
        0.0, 0.6
    )

    # Step 2: Single-row dict — raw + derived features
    row = {
        "SiO2_pct": input_data.SiO2_pct,
        "Fe2O3_pct": input_data.Fe2O3_pct,
        "dist_from_reef_axis_m": input_data.dist_from_reef_axis_m,
        "ferrous_mineral_index": ferrous_mineral_index,
        "clay_alteration_index": clay_alteration_index,
        "ndvi_proxy": ndvi_proxy,
        "soil_moisture_pct": input_data.soil_moisture_pct,
        "land_surface_temp_c": input_data.land_surface_temp_c,
        "rock_Lateritic Ore": 0,
        "rock_Gondite (Primary Ore)": 0,
        "rock_Kodurite/Gneiss (Host Rock)": 0,
    }
    row[f"rock_{input_data.rock_type}"] = 1

    # Step 3: DataFrame + column order training se match
    X = pd.DataFrame([row])
    X = X.reindex(columns=feature_cols_A, fill_value=0)

    # Step 4: Ensemble-level prediction (jo model normally deta hai — sab trees ka average)
    prediction = model_grade.predict(X)[0]

    # Step 5: Individual tree predictions nikaalo — confidence ke liye
    tree_predictions = np.array([tree.predict(X)[0] for tree in model_grade.estimators_])
    prediction_std = tree_predictions.std()

    # Step 6: Std dev ko human-readable confidence label mein convert karo
    # Thresholds calibrated from actual training-set quartiles (25th=1.72, 75th=2.87)
    if prediction_std < 0.46:
        confidence_level = "High"
    elif prediction_std < 2.42:
        confidence_level = "Moderate"
    else:
        confidence_level = "Low"

    confidence_note = (
        f"{confidence_level} confidence (tree agreement std dev: ±{prediction_std:.2f}%, "
        f"across {len(tree_predictions)} trees). "
        f"Model overall R²=0.9548; dist_from_reef_axis_m dominant (83.6% importance)."
    )

    return GradePrediction(
        predicted_Mn_grade_pct=round(float(prediction), 2),
        confidence_note=confidence_note
    )
    
@app.post("/predict_shortfall", response_model=ShortfallPrediction)
def predict_shortfall(input_data: ShortfallInput):
    # Step 1: Row banao — koi derived feature ya encoding nahi chahiye yahan
    row = {
        "rainfall_mm": input_data.rainfall_mm,
        "equipment_failure_hours": input_data.equipment_failure_hours,
        "haul_cycle_time_min": input_data.haul_cycle_time_min,
        "planned_tonnage": input_data.planned_tonnage,
        "blasting_delay_hours": input_data.blasting_delay_hours,
    }
    
    X = pd.DataFrame([row])
    X = X.reindex(columns=feature_cols_B, fill_value=0)
    
    # Step 2: Ensemble prediction + tree spread (Model A jaisa hi pattern)
    prediction = model_shortfall.predict(X)[0]
    tree_predictions = np.array([tree.predict(X)[0] for tree in model_shortfall.estimators_])
    prediction_std = tree_predictions.std()
    
    if prediction_std < 0.46:
        confidence_level = "High"
    elif prediction_std < 2.42:
        confidence_level = "Moderate"
    else:
        confidence_level = "Low"
        
    # Step 3: Shortfall % ko actual tonnage mein convert karo — actionable insight
    predicted_tonnage = input_data.planned_tonnage * (1 - prediction / 100)

    confidence_note = (
        f"{confidence_level} confidence (tree std dev: ±{prediction_std:.2f}%, "
        f"across {len(tree_predictions)} trees). Model overall R²=0.8139; "
        f"rainfall_mm (47.3%) + haul_cycle_time_min (36.3%) are dominant drivers."
    )

    return ShortfallPrediction(
        predicted_shortfall_pct=round(float(prediction), 2),
        predicted_actual_tonnage=round(float(predicted_tonnage), 1),
        confidence_note=confidence_note
    )


def generate_recommendations(input_data: ShortfallInput, shortfall_pct: float) -> list[PrescriptiveAction]:
    actions = []

    # RULE 1: Mine Schedule Adjustment — rainfall-driven (calibrated: 90th percentile = 32.4mm)
    if input_data.rainfall_mm > 30:
        severity = "Critical" if input_data.rainfall_mm > 60 else "High"
        actions.append(PrescriptiveAction(
            category="Mine Schedule Adjustment",
            action=f"Defer non-critical overburden removal to dry-weather window; "
                   f"reallocate {'50%' if severity=='Critical' else '25%'} of shift capacity to drier pit zones.",
            reasoning=f"Rainfall ({input_data.rainfall_mm}mm) exceeds the 90th-percentile threshold (32.4mm) "
                      f"seen in 365 days of operations — this is the dominant shortfall driver (46.6% importance).",
            priority=severity
        ))

    # RULE 2: Equipment Re-deployment — calibrated: 75th=1.2h, 90th=2.2h
    if input_data.equipment_failure_hours > 1.2:
        actions.append(PrescriptiveAction(
            category="Equipment Re-deployment",
            action="Dispatch standby haul truck / loader from reserve fleet to affected zone within 2 hours.",
            reasoning=f"Equipment downtime ({input_data.equipment_failure_hours}h) exceeds 75th-percentile "
                      f"baseline (1.2h) for this operation.",
            priority="High" if input_data.equipment_failure_hours > 2.2 else "Moderate"
        ))

    # RULE 3: Haul route audit — calibrated: 75th=24.1min, 90th=26.3min
    if input_data.haul_cycle_time_min > 24:
        actions.append(PrescriptiveAction(
            category="Equipment Re-deployment",
            action="Audit haul route for congestion/detours; consider adding a second haul route "
                   "or repositioning loading points closer to active faces.",
            reasoning=f"Haul cycle time ({input_data.haul_cycle_time_min} min) exceeds the 75th-percentile "
                      f"baseline (24.1 min) — second-largest shortfall driver (35.9% importance).",
            priority="High" if input_data.haul_cycle_time_min > 26.3 else "Moderate"
        ))

    # RULE 4: Blasting Optimization — calibrated: median=0, 90th=0.70h
    if input_data.blasting_delay_hours > 0.5:
        actions.append(PrescriptiveAction(
            category="Blasting Optimization",
            action="Pre-clear blast approvals during forecasted dry windows; shift blast timing to "
                   "early shift before rainfall onset.",
            reasoning=f"Blasting delay ({input_data.blasting_delay_hours}h) is well above the typical "
                      f"zero-delay baseline (median=0h across 365 days), compounding with rainfall-driven holds.",
            priority="High" if input_data.blasting_delay_hours > 1.5 else "Moderate"
        ))

    if not actions:
        actions.append(PrescriptiveAction(
            category="Status",
            action="No corrective action required — operational parameters within normal range.",
            reasoning=f"Predicted shortfall ({shortfall_pct:.1f}%) is within acceptable operational variance.",
            priority="Low"
        ))

    return actions


@app.post("/prescriptive-recommendations", response_model=PrescriptiveResponse)
def prescriptive_recommendations(input_data: ShortfallInput):
    # Step 1: Pehle Model B se shortfall predict karo (Piece 4 ka poora endpoint reuse)
    shortfall_response = predict_shortfall(input_data)

    # Step 2: Uss prediction ko rule-engine ko pass karo
    actions = generate_recommendations(input_data, shortfall_response.predicted_shortfall_pct)

    # Step 3: Dono cheezein ek combined response mein wrap karo
    return PrescriptiveResponse(
        shortfall_prediction=shortfall_response,
        recommended_actions=actions
    )