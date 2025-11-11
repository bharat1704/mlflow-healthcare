import mlflow
import mlflow.sklearn

def load_model(model_uri: str):
    mlflow.set_tracking_uri("http://127.0.0.1:5000")
    return mlflow.sklearn.load_model(model_uri)

# import mlflow
# mlflow.set_tracking_uri("http://127.0.0.1:5000")
#
# model = mlflow.sklearn.load_model("runs:/2610642f49fd4e32835e434b4c9d4615/model")
# print("Model loaded successfully")
