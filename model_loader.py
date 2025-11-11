import mlflow
import mlflow.sklearn

def load_model(model_uri: str):
    return mlflow.sklearn.load_model(model_uri)
