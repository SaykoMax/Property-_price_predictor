from fastapi import FastAPI
import pandas as pd
import logging
from datetime import datetime
import uuid

from app.model_loader import load_model
from app.schemas import PropertyRequest, BatchPropertyRequest
app = FastAPI(title="Real Estate Price Predictor")

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@app.get("/")
def home():
    return {"message": "Real Estate Price Prediction API is running 🚀"}


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "model_loaded": True,
        "version": "1.0.0"
    }


@app.post("/predict")
def predict_price(request: PropertyRequest):
    try:
        model = load_model()

        input_df = pd.DataFrame([request.dict()])

        start_time = datetime.now()

        prediction = model.predict(input_df)[0]

        latency = (datetime.now() - start_time).total_seconds()

        margin = prediction * 0.1

        prediction_id = str(uuid.uuid4())

        logger.info(
            f"Prediction ID: {prediction_id}, "
            f"Price: {prediction:.2f}, "
            f"Latency: {latency:.4f}s"
        )

        return {
            "prediction_id": prediction_id,
            "predicted_price": round(float(prediction), 2),
            "currency": "INR",
            "confidence_interval": {
                "lower_bound": round(float(prediction - margin), 2),
                "upper_bound": round(float(prediction + margin), 2)
            },
            "latency_seconds": latency,
            "model_version": "1.0.0"
        }

    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        return {"error": "Prediction failed"}
    
@app.post("/batch")
def batch_predict(request: BatchPropertyRequest):
    model = load_model()

    input_data = [prop.dict() for prop in request.properties]
    input_df = pd.DataFrame(input_data)

    predictions = model.predict(input_df)

    results = []

    for pred in predictions:
        margin = pred * 0.1
        results.append({
            "predicted_price": round(float(pred), 2),
            "confidence_interval": {
                "lower_bound": round(float(pred - margin), 2),
                "upper_bound": round(float(pred + margin), 2)
            }
        })

    return {
        "total_records": len(results),
        "predictions": results,
        "model_version": "1.0.0"
    }