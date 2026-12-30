# End-to-End MLOps Platform with Drift Monitoring

An end-to-end production-ready Machine Learning pipeline for **Customer Churn Prediction**, featuring experiment tracking, containerized API serving, automated statistical data drift monitoring, unit testing, and CI/CD.

## Architecture
`Raw Data -> Train & Track (MLflow + XGBoost) -> Serve (FastAPI + Docker) -> Monitor (KS Test Drift Report) -> CI/CD (GitHub Actions + Pytest)`

## Key Features
- **Model Training & Experiment Tracking:** Trains an XGBoost classifier on the Telco Customer Churn dataset and logs parameters, metrics, and artifacts to **MLflow**.
- **Real-Time Inference API:** Serves predictions via **FastAPI** (`/predict`, `/health`) with automatic request validation and live production logging (`data/production_logs.csv`).
- **Automated Drift Detection:** Compares incoming production logs against the baseline reference dataset using a **two-sample Kolmogorov–Smirnov (KS) test** (`scipy.stats.ks_2samp`), generating an HTML drift report (`reports/drift_report.html`) and exiting with a non-zero flag when feature drift exceeds 30%.
- **Containerization & CI/CD:** Packaged with **Docker** and automated via **GitHub Actions** to run `pytest` on every push and pull request.

## Model Performance
- **ROC-AUC:** `0.8174`
- **F1 Score:** `0.5319`

## Quick Start
```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train model & log to MLflow
python src/train.py

# 3. Start FastAPI server
uvicorn app.main:app --reload
# Open [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

# 4. Run drift monitoring
python src/drift_monitor.py
# View reports/drift_report.html

# 5. Run unit tests
pytest