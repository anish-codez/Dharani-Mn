# 🌍 Dharani-Mn

> **Dharani** (धरणी) = Earth · **Mn** = Manganese
> A satellite + machine-learning decision-support system for manganese mining.

![Status](https://img.shields.io/badge/status-in%20progress-orange)
![Development](https://img.shields.io/badge/development-on%20hold-lightgrey)
![Phases](https://img.shields.io/badge/phases%20complete-3%20of%205-blue)

---

## ⚠️ Project Status: In Progress (Currently On Hold)

This is a **personal project** and it is **currently paused**. I had to shift my focus to other important commitments, so active development is on hold for now. Phases 1–3 are complete and working; the frontend and pitch phases are still pending. I plan to resume when time permits.

Feedback, suggestions and issues are welcome, but please expect slow responses.

---

## 📌 Problem Statement

Using AI/ML and space technology to help identify manganese reserves and address production shortfalls in open-cast mining.

**Reference site:** Dongri Buzurg open-cast manganese mine, Bhandara, Maharashtra (Sausar Belt geology, Gondite/Kodurite deposits).

> **Disclaimer:** This is an independent learning/personal project. It is not affiliated with, endorsed by, or built using any proprietary data from MOIL Limited. All datasets here are **synthetic**.

---

## 🎯 What This Project Does

Dharani-Mn tries to answer two practical questions a mine planner would ask:

1. **Grade prediction:** What is the likely manganese grade (`Mn_grade_pct`) at a location, based on geological and satellite-derived spectral features?
2. **Shortfall prediction:** Given today's operational conditions, how far below target will production fall (`shortfall_pct`), and what should be changed to fix it?

---

## ✅ Progress So Far

| Phase | Description | Status |
|-------|-------------|--------|
| 1 | Domain physics and synthetic data generation (boreholes and daily production logs) | ✅ Done |
| 2 | Spectral indices (Sentinel-2) and Scikit-Learn model training | ✅ Done |
| 3 | FastAPI backend and rule-based prescriptive optimization engine | ✅ Done |
| 4 | Next.js frontend dashboard (metrics, sliders, pit map) | ⏸️ Not started |
| 5 | Pitch deck and project defense material | ⏸️ Not started |

### Phase 1: Synthetic Data
Real mining data is proprietary, so standalone generator scripts produce geologically and operationally plausible CSVs:
- `drillhole_data.csv`: borehole data with reef-axis grade decay (grade falls with distance from the mineralized reef).
- `daily_production_logs.csv`: daily haulage and production logs, with monsoon rainfall affecting haul-cycle times and output.

### Phase 2: Models
`train_models.py` trains two **Random Forest regressors** and saves them as `.pkl` files:
- **Model A:** predicts `Mn_grade_pct` from geological and spectral features.
- **Model B:** predicts `shortfall_pct` from operational variables.

Spectral features used: Iron Oxide Ratio, Ferrous Mineral Index, Clay/Alteration Index, NDVI (derived from Sentinel-2 NIR, SWIR1, SWIR2 bands).

### Phase 3: FastAPI Backend
Three endpoints, with Pydantic request validation:

| Endpoint | Purpose |
|----------|---------|
| `/predict-grade` | Predict Mn grade for given inputs |
| `/predict-shortfall` | Predict production shortfall percentage |
| `/prescriptive-recommendations` | Rule-based suggestions to reduce the predicted shortfall |

Notable design choices:
- **Confidence scoring** is computed from the spread (standard deviation) across Random Forest trees, not hardcoded.
- **Thresholds** are calibrated from dataset percentiles rather than picked arbitrarily.
- **`reindex()` on one-hot encoded inputs** keeps column order identical to training, which prevents silent prediction errors in production.

---

## 🧠 Why Random Forest?

- The dataset is small and tabular, where tree ensembles usually do better than deep neural networks.
- Geological relationships are non-linear and have interactions that linear regression cannot capture.
- Feature importance is easy to inspect and explain.
- Tree spread gives a natural, explainable uncertainty estimate.
- It needs far less tuning than XGBoost/LightGBM for a dataset of this size.

---

## 🛠️ Tech Stack

- **ML:** Python, scikit-learn, pandas, NumPy, joblib
- **Backend:** FastAPI, Pydantic, Uvicorn
- **Remote sensing context:** Sentinel-2 (NIR, SWIR1, SWIR2)
- **Frontend (planned):** Next.js

---

## 🚀 Running Locally

```bash
# 1. Clone the repo
git clone <your-repo-url>
cd <repo-folder>

# 2. Create a virtual environment and install dependencies
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt

# 3. Generate the synthetic data
#    (run the generator scripts that produce the two CSV files)

# 4. Train the models
python train_models.py

# 5. Start the API
uvicorn main:app --reload
```

Then open **http://127.0.0.1:8000/docs** for the interactive Swagger UI.

> Adjust file names (such as `main:app`) to match your actual folder structure.

---

## 🗺️ Roadmap (When Development Resumes)

- [ ] Phase 4: Next.js dashboard with KPI metrics, what-if sliders and a pit map
- [ ] Phase 5: Pitch deck and defense notes
- [ ] Validate the approach on real or publicly available geological data
- [ ] Add automated tests for the API endpoints
- [ ] Dockerize backend and frontend

---

## 📄 License

Add a license of your choice (for example MIT) before making the repo public.

---

## 🙋 Author

**Anish**: student, learning ML and full-stack development by building real-world projects.
