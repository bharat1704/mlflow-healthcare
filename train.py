import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score, accuracy_score

mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("patient-readmission")

df = pd.read_csv("data/patient_readmission.csv")

X = df.drop("readmitted", axis=1)
y = df["readmitted"]

num_cols = ["age", "blood_pressure", "glucose_level",
            "hospital_stay_length", "num_previous_admissions"]
cat_cols = ["gender", "diagnosis_code"]

preprocess = ColumnTransformer(
    [
        ("num", "passthrough", num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)
    ]
)

params = {
    "learning_rate": 0.05,
    "n_estimators": 200,
    "max_depth": 3
}

pipe = Pipeline([
    ("preprocess", preprocess),
    ("model", GradientBoostingClassifier(
        learning_rate=params["learning_rate"],
        n_estimators=params["n_estimators"],
        max_depth=params["max_depth"]
    ))
])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

with mlflow.start_run() as run:
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)

    acc = accuracy_score(y_test, preds)
    auc = roc_auc_score(y_test, preds)

    mlflow.log_params(params)
    mlflow.log_metric("accuracy", acc)
    mlflow.log_metric("auc", auc)
    mlflow.sklearn.log_model(pipe, "model")

    model_uri = f"runs:/{run.info.run_id}/model"

    print("Run ID:", run.info.run_id)
    print("Accuracy:", acc)
    print("AUC:", auc)
