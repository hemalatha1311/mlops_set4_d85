from fastapi import FastAPI
import pandas as pd
import joblib

app = FastAPI()

# Load trained model
model = joblib.load("delivery_model.pkl")

@app.get("/")
def home():
    return {
        "message": "Delivery Prediction API is running"
    }

@app.post("/predict")
def predict(data: dict):

    input_data = pd.DataFrame([data])

    prediction = model.predict(input_data)

    return {
        "delivery_status": str(prediction[0])
    }
