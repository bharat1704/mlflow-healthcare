import pandas as pd
import numpy as np
import os

np.random.seed(42)

rows = 5000

age = np.random.randint(20, 90, rows)
blood_pressure = np.random.randint(90, 180, rows)
glucose_level = np.random.randint(70, 200, rows)
hospital_stay_length = np.random.randint(1, 15, rows)
num_previous_admissions = np.random.randint(0, 6, rows)
gender = np.random.choice(["Male", "Female"], rows)
diagnosis_code = np.random.choice(["D1", "D2", "D3", "D4"], rows)

readmitted = (
    (age > 60).astype(int)
    + (glucose_level > 150).astype(int)
    + (num_previous_admissions > 2).astype(int)
)
readmitted = (readmitted >= 2).astype(int)

df = pd.DataFrame({
    "age": age,
    "blood_pressure": blood_pressure,
    "glucose_level": glucose_level,
    "hospital_stay_length": hospital_stay_length,
    "num_previous_admissions": num_previous_admissions,
    "gender": gender,
    "diagnosis_code": diagnosis_code,
    "readmitted": readmitted
})

os.makedirs("data", exist_ok=True)
df.to_csv("data/patient_readmission.csv", index=False)

print("Dataset generated at data/patient_readmission.csv")
