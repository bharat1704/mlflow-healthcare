from fastapi import FastAPI
from pydantic import BaseModel
import mlflow.sklearn
from model_loader import load_model

# Set run ID here after training
RUN_ID = "81f91a978bf34c8a9db10c3cdad9f0e3"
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
