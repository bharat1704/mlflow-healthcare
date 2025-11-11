from fastapi import FastAPI
from pydantic import BaseModel
import mlflow.sklearn
from model_loader import load_model

# Set run ID here after training
RUN_ID = "2610642f49fd4e32835e434b4c9d4615"
MODEL_URI = f"runs:/{RUN_ID}/model"
model = load_model(MODEL_URI)
app = FastAPI(title="Healthcare Readmission Predictor")


class PatientData(BaseModel):
    age: int
    blood_pressure: int
    glucose_level: int
    hospital_stay_length: int
    num_previous_admissions: int
    gender: str
    diagnosis_code: str


@app.post("/predict")
def predict(data: PatientData):
    df = [data.dict()]
    pred = model.predict(df)[0]
    return {"readmission_prediction": int(pred)}
