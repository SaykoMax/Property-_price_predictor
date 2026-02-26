import pandas as pd
import numpy as np
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import mean_absolute_error, r2_score
from xgboost import XGBRegressor

DATA_PATH = r"D:\C DRIVE\Downloads\house_prices.csv"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "..", "models", "production_model.pkl")


def load_data():
    df = pd.read_csv(DATA_PATH)
    return df


def build_pipeline(numeric_features, categorical_features):
    numeric_transformer = StandardScaler()
    categorical_transformer = OneHotEncoder(handle_unknown="ignore")

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )

    model = XGBRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=5,
        random_state=42
    )

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    return pipeline


def train():
    df = load_data()

    # Drop ID column (not useful for prediction)
    df = df.drop(columns=["Property_ID"])

    X = df.drop(columns=["Price"])
    y = df["Price"]

    numeric_features = ["Area", "Bedrooms", "Bathrooms", "Age"]
    categorical_features = ["Location", "Property_Type"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    pipeline = build_pipeline(numeric_features, categorical_features)

    pipeline.fit(X_train, y_train)

    preds = pipeline.predict(X_test)

    mae = mean_absolute_error(y_test, preds)
    r2 = r2_score(y_test, preds)

    print("\n📊 MODEL PERFORMANCE")
    print("----------------------")
    print(f"MAE: ₹{mae:,.2f}")
    print(f"R² Score: {r2:.4f}")

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)

    print(f"\n✅ Model saved at: {MODEL_PATH}")


if __name__ == "__main__":
    train()