"""
Dharani-Mn | Phase 1: Synthetic Dataset Generator
Generates geologically & operationally realistic data for
Dongri Buzurg Manganese Mine, Bhandara (MOIL Limited).

Author: Anish Dubey | Hackathon: Smart India Hackathon 2026
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta

# -----------------------------------------------------------------
# REPRODUCIBILITY: same seed = same "random" numbers every run.
# Critical for hackathon demos — judges should see consistent results.
# -----------------------------------------------------------------
np.random.seed(42)

# Mine center coordinates (Dongri Buzurg, Bhandara)
MINE_LAT, MINE_LON = 21.5478, 79.6822


# ===================================================================
# PART A: DRILLHOLE (BOREHOLE) DATA
# ===================================================================
def generate_drillhole_data(n_holes=60, max_depth=40, sample_interval=5):
    """
    Simulates exploration borehole logging.

    GEOLOGICAL MODEL (Sausar Belt logic):
    Mn ore bodies here occur as a 'reef' — a tabular zone striking
    roughly NE-SW (~N45E), formed by Precambrian metasedimentary
    folding. Grade is NOT random — it's highest near the reef's
    center axis and fades outward (like a ridge, not scattered dots).

    We also model SUPERGENE ENRICHMENT: near-surface weathering
    (rainwater leaching silica over millions of years) concentrates
    Mn in the top ~8m laterite cap, then grade settles to a lower
    'primary ore' baseline below that.
    """
    records = []
    hole_id = 1

    # Reef strike angle in radians (NE-SW trend, ~45 degrees)
    strike_angle = np.radians(45)

    for _ in range(n_holes):
        # --- Scatter boreholes across an 800m x 600m exploration grid ---
        # 1 degree latitude ~ 111,000m, so we convert meters -> degrees
        dx_m = np.random.uniform(-400, 400)   # east-west offset in meters
        dy_m = np.random.uniform(-300, 300)   # north-south offset in meters
        lat = MINE_LAT + (dy_m / 111000)
        lon = MINE_LON + (dx_m / (111000 * np.cos(np.radians(MINE_LAT))))

        # --- Rotate (dx, dy) into "distance from reef axis" ---
        # This is basic coordinate geometry: project the point onto
        # an axis perpendicular to the reef strike. Points ON the
        # reef axis get distance ~0 (highest grade potential).
        dist_from_axis = abs(dx_m * np.sin(strike_angle) - dy_m * np.cos(strike_angle))

        hole_name = f"DB-{hole_id:03d}"
        depths = np.arange(0, max_depth, sample_interval)

        for depth_from in depths:
            depth_to = depth_from + sample_interval

            # --- Base grade: Gaussian falloff from reef axis ---
            # sigma=150m means grade meaningfully drops beyond ~300m from axis
            peak_grade = 42.0  # MOIL high-grade ore can reach ~42-54% Mn
            sigma = 150
            axis_grade = peak_grade * np.exp(-(dist_from_axis ** 2) / (2 * sigma ** 2))

            # --- Depth effect: supergene enrichment in top 8m ---
            if depth_from < 8:
                depth_bonus = np.random.uniform(3, 8)   # weathered zone boost
                rock_type = "Lateritic Ore"
            elif depth_from < 25:
                depth_bonus = 0
                rock_type = "Gondite (Primary Ore)"
            else:
                depth_bonus = -np.random.uniform(2, 6)  # grade tapers with depth
                rock_type = "Kodurite/Gneiss (Host Rock)"

            # --- Add natural geological noise (heterogeneity) ---
            noise = np.random.normal(0, 2.5) # to simulate heterogenity in ore distribution
            mn_grade = np.clip(axis_grade + depth_bonus + noise, 2.0, 54.0) # limiting step basically

            # --- Gangue minerals: SiO2 and Fe2O3 dilute Mn grade ---
            # Real ore chemistry: as Mn% rises, silica% tends to fall (inverse relation)
            sio2 = np.clip(35 - (mn_grade * 0.45) + np.random.normal(0, 3), 3, 40)
            fe2o3 = np.clip(8 + np.random.normal(0, 2.5), 1, 20)

            records.append({
                "hole_id": hole_name,
                "latitude": round(lat, 6),
                "longitude": round(lon, 6),
                "depth_from_m": depth_from,
                "depth_to_m": depth_to,
                "Mn_grade_pct": round(mn_grade, 2),
                "SiO2_pct": round(sio2, 2),
                "Fe2O3_pct": round(fe2o3, 2),
                "rock_type": rock_type,
                "dist_from_reef_axis_m": round(dist_from_axis, 1),
            })
        hole_id += 1

    return pd.DataFrame(records)


# ===================================================================
# PART B: DAILY PRODUCTION LOGS
# ===================================================================
def generate_production_logs(n_days=365, start_date="2024-01-01"):
    """
    Simulates daily open-cast haulage operations.

    OPERATIONAL PHYSICS MODEL:
    1. Rainfall follows Indian monsoon seasonality (June-Sept spike).
    2. Wet conditions -> muddy haul roads -> slower truck cycle time
       AND higher equipment failure probability (skidding, bogging).
    3. Fewer completed haul cycles -> lower tonnage -> shortfall
       against MOIL's planned daily target.
    """
    dates = pd.date_range(start=start_date, periods=n_days, freq="D")
    records = []

    PLANNED_TONNAGE = 2200       # MOIL daily target (tonnes) - assumption
    TRUCK_CAPACITY = 35          # tonnes per dumper (typical open-cast fleet)
    FLEET_SIZE = 10               # number of active dumpers
    SHIFT_HOURS = 20              # operating hours/day (3 shifts - maintenance window)
    BASE_CYCLE_MIN = 22           # dry-condition haul cycle time (load+haul+dump+return)

    for date in dates:
        month = date.month

        # --- Rainfall model: monsoon (Jun-Sep) has high probability + intensity ---
        if month in [6, 7, 8, 9]:
            is_rain_day = np.random.random() < 0.65          # 65% rain days in monsoon
            rainfall_mm = np.random.gamma(shape=2.5, scale=15) if is_rain_day else 0
        else:
            is_rain_day = np.random.random() < 0.08           # rare off-season showers
            rainfall_mm = np.random.gamma(shape=1.5, scale=5) if is_rain_day else 0
        rainfall_mm = round(min(rainfall_mm, 150), 1)  # cap extreme outliers

        # --- Equipment failure: Poisson process, lambda scales with rainfall ---
        # More rain = muddier pit = higher chance of truck bogging/skidding
        failure_lambda = 0.3 + (rainfall_mm / 50)
        equipment_failure_hours = round(np.random.poisson(failure_lambda) * np.random.uniform(0.5, 2.5), 2)
        equipment_failure_hours = min(equipment_failure_hours, SHIFT_HOURS - 2)

        # --- Haul cycle time: base + rainfall penalty (nonlinear beyond 40mm) ---
        rain_penalty = 0.12 * rainfall_mm + (0.01 * max(0, rainfall_mm - 40) ** 1.3)
        haul_cycle_min = round(BASE_CYCLE_MIN + rain_penalty + np.random.normal(0, 1.5), 2)
        haul_cycle_min = max(haul_cycle_min, BASE_CYCLE_MIN)  # can't be faster than dry baseline

        # --- Derive tonnage from operating hours, cycle time, fleet ---
        available_hours = SHIFT_HOURS - equipment_failure_hours
        trips_per_truck = (available_hours * 60) / haul_cycle_min
        efficiency = np.random.uniform(0.82, 0.98)  # operator/weather variance
        actual_tonnage = round(trips_per_truck * TRUCK_CAPACITY * FLEET_SIZE * efficiency / 10, 1)
        # (÷10 normalizes trip count to realistic daily fleet-wide loads)

        shortfall_pct = round(((PLANNED_TONNAGE - actual_tonnage) / PLANNED_TONNAGE) * 100, 2)

        records.append({
            "date": date.strftime("%Y-%m-%d"),
            "rainfall_mm": rainfall_mm,
            "equipment_failure_hours": equipment_failure_hours,
            "haul_cycle_time_min": haul_cycle_min,
            "planned_tonnage": PLANNED_TONNAGE,
            "actual_tonnage": actual_tonnage,
            "shortfall_pct": shortfall_pct,
        })

    return pd.DataFrame(records)


# ===================================================================
# MAIN: Run both generators, save to CSV
# ===================================================================
if __name__ == "__main__":
    print("Generating drillhole_data.csv ...")
    drillhole_df = generate_drillhole_data()
    drillhole_df.to_csv("drillhole_data.csv", index=False)
    print(f"  -> {len(drillhole_df)} rows saved. Sample:\n{drillhole_df.head(3)}\n")

    print("Generating daily_production_logs.csv ...")
    production_df = generate_production_logs()
    production_df.to_csv("daily_production_logs.csv", index=False)
    print(f"  -> {len(production_df)} rows saved. Sample:\n{production_df.head(3)}\n")

    print("Done! Both CSV files created in current directory.")