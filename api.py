
#  STEP 2: THE API 


import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

app = FastAPI(title="Weather Predictor API")

# Load the saved model ONCE when the server starts
saved = joblib.load("weather_model.pkl")
model = saved["model"]
LOOKBACK = saved["lookback"]


# This describes what ONE day of data must look like
class Day(BaseModel):
    temp_min_c: float
    temp_max_c: float


# This describes what the customer sends us
class PredictRequest(BaseModel):
    last_days: list[Day]


@app.get("/")
def home():
    return {"message": "Weather API is running!",
            "tip": "Open /docs to try it"}


@app.post("/predict")
def predict(req: PredictRequest):
    """Send the last 3 days, get tomorrow's min and max."""
    if len(req.last_days) != LOOKBACK:
        raise HTTPException(
            status_code=400,
            detail=f"Please send exactly {LOOKBACK} days.")
    numbers = []
    for d in req.last_days:
        numbers += [d.temp_min_c, d.temp_max_c]
    result = model.predict([numbers])[0]
    return {"tomorrow_min_c": round(float(result[0]), 1),
            "tomorrow_max_c": round(float(result[1]), 1)}


@app.get("/predict-tomorrow")
def predict_from_file():
    """Uses the last 3 days from weather_data.csv automatically."""
    df = pd.read_csv("weather_data.csv")
    last = df[["temp_min_c", "temp_max_c"]].values[-LOOKBACK:].flatten()
    result = model.predict([last])[0]
    return {"tomorrow_min_c": round(float(result[0]), 1),
            "tomorrow_max_c": round(float(result[1]), 1)}
