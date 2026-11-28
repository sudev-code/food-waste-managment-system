# CleanLoop: Smart Waste Disposal Platform

An analytics, machine learning, and soft computing platform for urban waste classification, bin overflow forecasting, fuzzy collection prioritisation, and capacitated route optimisation — grounded in **India's Solid Waste Management (SWM) Rules, 2026** and Delhi municipal baselines.

## Honesty & Data Provenance
| Source / Table | Origin | License | Real or Simulated |
|---|---|---|---|
| India SWM Rules, 2026 | MoEFCC / PIB (PRID 2219676) & CPCB | Public Govt Notification | **Real** |
| Delhi MSW Baseline | Economic Survey of Delhi 2025-26 / DPCC (~11,862 TPD; 7,641 TPD capacity) | Public Municipal Report | **Real** |
| TrashNet | `github.com/garythung/trashnet` (2,527 images, 6 classes) | MIT License | **Real** |
| TACO | `github.com/pedropro/TACO` (1,500 images, 4,787 annotations) | MIT License | **Real** |
| Smart Bin Sensors & Fleet Logs | `simulator/generate_data.py` (`seed=42`) | MIT | **Simulated** |

Every chart, table, and prediction derived from simulated telemetry carries a visible **"Simulated data"** badge in the UI.

## Repository Structure
- `/data` — Verified SWM Rules 2026 config, SQLite DB (`cleanloop.db`), and computed ML bundle (`computed_bundle.json`)
- `/simulator` — Seeded Delhi smart-bin & fleet simulator (`generate_data.py`)
- `/ml` — Real ML & Soft Computing pipeline (`run_all_models.py`: Neural Net, GBDT, Mamdani FIS, K-Means/PCA/DBSCAN, Genetic Algorithm + Google OR-Tools CVRP)
- `/backend` — FastAPI REST + SSE server (`app.py`)
- `/frontend` & `index.html` — Self-contained 6-page interactive web application
- `/docs` — Model cards & evaluation methodology

## Quickstart (One Command Each)
```bash
# 1. Simulate data & build SQLite DB
python3 simulator/generate_data.py

# 2. Run all ML & Soft Computing models (including Google OR-Tools CVRP)
python3 ml/run_all_models.py

# 3. Open the standalone website or start the FastAPI server
open index.html
uvicorn backend.app:app --reload --port 8000
```
