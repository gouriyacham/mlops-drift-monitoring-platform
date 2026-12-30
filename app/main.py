import os
import csv
from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
from xgboost import XGBClassifier

app = FastAPI(title="Churn Prediction MLOps API")

model = XGBClassifier()
model.load_model("models/churn_model.json")

LOG_FILE = "data/production_logs.csv"

class CustomerData(BaseModel):
    tenure: float
    MonthlyCharges: float
    TotalCharges: float

@app.get("/health")
def health_check():
    return {"status": "healthy"}

@app.post("/predict")
def predict(data: CustomerData):
    input_df = pd.DataFrame([data.model_dump()])
    prob = float(model.predict_proba(input_df)[0][1])
    pred = int(prob >= 0.5)

    # Append incoming request to production logs for drift monitoring
    os.makedirs("data", exist_ok=True)
    file_exists = os.path.isfile(LOG_FILE)
    with open(LOG_FILE, mode="a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["tenure", "MonthlyCharges", "TotalCharges"])
        if not file_exists:
            writer.writeheader()
        writer.writerow(data.model_dump())

    return {"churn_prediction": pred, "churn_probability": round(prob, 4)}