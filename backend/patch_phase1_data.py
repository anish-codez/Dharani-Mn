"""
Dharani-Mn | Phase 1.5 PATCH
=============================
PS ke explicit requirement ke according 3 naye space-tech / operational
features add kar rahe hain jo Phase 1 mein miss ho gaye the:
  1. soil_moisture_pct       -> drillhole_data.csv (reserve mapping)
  2. land_surface_temp_c     -> drillhole_data.csv (reserve mapping)
  3. blasting_delay_hours    -> daily_production_logs.csv (shortfall)

Ye script EXISTING CSVs ko load karke naye columns ADD karta hai
aur wapas overwrite kar deta hai (backup pehle bana lena!).
"""

import numpy as np
import pandas as pd

np.random.seed(42)

# -----------------------------------------------------------------------
# PART A: DRILLHOLE DATA -- Add soil_moisture_pct + land_surface_temp_c
# -----------------------------------------------------------------------
drillholes = pd.read_csv("drillhole_data.csv")
n = len(drillholes)

# Soil Moisture: clay-rich alteration zones (jo reef axis ke paas hain)
# zyada moisture retain karte hain. Isliye dist_from_reef_axis_m badhne
# par moisture GHATTA hai (inverse relation), Fe2O3 (oxide content)
# badhne par moisture BADHTA hai (clay association).
drillholes["soil_moisture_pct"] = (
    22.0
    - 0.006 * drillholes["dist_from_reef_axis_m"]
    + 0.15 * drillholes["Fe2O3_pct"]
    + np.random.normal(0, 1.5, n)
).clip(5.0, 40.0)

# Land Surface Temperature: dense oxide-rich ore bodies ka thermal
# inertia zyada hota hai -> din mein thoda KAM garam dikhte hain
# (slower heating) compared to barren rock. Isliye reef axis ke paas
# (high Fe2O3/Mn zones) temperature THODA KAM.
drillholes["land_surface_temp_c"] = (
    34.0
    + 0.003 * drillholes["dist_from_reef_axis_m"]
    - 0.08 * drillholes["Fe2O3_pct"]
    + np.random.normal(0, 0.8, n)
).clip(24.0, 42.0)

drillholes.to_csv("drillhole_data.csv", index=False)
print(f"✅ drillhole_data.csv patched. New shape: {drillholes.shape}")
print(drillholes[["dist_from_reef_axis_m", "Fe2O3_pct",
                   "soil_moisture_pct", "land_surface_temp_c"]].head())

# -----------------------------------------------------------------------
# PART B: PRODUCTION LOGS -- Add blasting_delay_hours
# -----------------------------------------------------------------------
production = pd.read_csv("daily_production_logs.csv")
n2 = len(production)

# Blasting delays mostly rain-triggered safety protocols ki wajah se
# hote hain (wet explosives handle karna risky hai), plus ek random
# "rock hardness zone" factor jo din-ba-din vary karta hai
# independent of rainfall (geological heterogeneity).
production["blasting_delay_hours"] = np.maximum(
    0,
    0.035 * production["rainfall_mm"]
    - 1.0
    + np.random.normal(0, 0.9, n2)
).round(2).clip(0, 6.0)

production.to_csv("daily_production_logs.csv", index=False)
print(f"✅ daily_production_logs.csv patched. New shape: {production.shape}")
print(production[["rainfall_mm", "blasting_delay_hours", "shortfall_pct"]].head(10))