from pydantic import BaseModel, Field
from typing import Literal, List

class GradeInput(BaseModel):
    dist_from_reef_axis_m: float = Field(..., ge=0, description="Distance from reef axis in meters")
    Fe2O3_pct: float = Field(..., ge=0, le=100, description="Percentage of Fe2O3 in the sample")
    SiO2_pct: float = Field(..., ge=0, le=100, description="Percentage of SiO2 in the sample")
    SiO2_pct: float = Field(..., ge=0, le=100, description="Percentage of SiO2 in the sample")
    soil_moisture_pct: float = Field(..., ge=0, le=100, description="Soil moisture percentage")
    land_surface_temp_c: float = Field(..., description="Land surface temperature in Celsius")
    rock_type: Literal[
        "Lateritic Ore",
        "Gondite (Primary Ore)",
        "Kodurite/Gneiss (Host Rock)"
    ]
    
class GradePrediction(BaseModel):
    predicted_Mn_grade_pct: float
    confidence_note: str
    
class ShortfallInput(BaseModel):
    rainfall_mm: float = Field(..., ge=0, description="Forecasted/actual rainfall in mm")
    equipment_failure_hours: float = Field(..., ge=0, le=24, description="Hours of equipment downtime in the shift")
    haul_cycle_time_min: float = Field(..., gt=0, description="Average haul truck cycle time in minutes")
    planned_tonnage: float = Field(..., gt=0, description="Scheduled tonnage target for the day")
    blasting_delay_hours: float = Field(..., ge=0, le=24, description="Hours lost to blasting safety delays")

class ShortfallPrediction(BaseModel):
    predicted_shortfall_pct: float
    predicted_actual_tonnage: float
    confidence_note: str
    
class PrescriptiveAction(BaseModel):
    category: str
    action: str
    reasoning: str
    priority: str

class PrescriptiveResponse(BaseModel):
    shortfall_prediction: ShortfallPrediction
    recommended_actions: List[PrescriptiveAction]