import joblib
import os

BASE_DIR = os.path.dirname(os.path.dirname(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "production_model.pkl")

def load_model():
    global model
    if model is None:
        model = joblib.load(MODEL_PATH)
    return model