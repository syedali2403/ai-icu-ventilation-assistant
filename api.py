from pathlib import Path
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(
    title="Ventilation ML Research Prototype API",
    description="Synthetic educational demo only. Not for patient care or ventilator control.",
    version="0.1.0"
)
MODEL_PATH = Path("models/demo_random_forest.joblib")

class DemoInput(BaseModel):
    age_years: int = Field(ge=18, le=100)
    height_cm: float = Field(ge=130, le=220)
    weight_kg: float = Field(ge=25, le=250)
    sex_code: int = Field(ge=0, le=1, description="Synthetic categorical input: 0 or 1")

@app.get("/")
def root():
    return {"message": "Educational prototype only — not for clinical use."}

@app.post("/demo-predict")
def demo_predict(payload: DemoInput):
    if not MODEL_PATH.exists():
        raise HTTPException(status_code=503, detail="Model missing. Run python src/train_model.py.")
    bundle = joblib.load(MODEL_PATH)
    row = pd.DataFrame([payload.model_dump()], columns=bundle["features"])
    value = float(bundle["model"].predict(row)[0])
    return {
        "synthetic_model_output_l": round(value, 2),
        "notice": "Fictional model output only. Not a tidal-volume setting or medical recommendation."
    }
