import pandas as pd
import joblib

def test_dataset():
    df = pd.read_csv("set4_delivery_status (1).csv")

    assert df.shape[0] > 0
    assert "delivery_status" in df.columns

def test_model_loading():
    model = joblib.load("delivery_model.pkl")

    assert model is not None

def test_model_prediction():
    df = pd.read_csv("set4_delivery_status (1).csv")

    X = df.drop("delivery_status", axis=1)

    model = joblib.load("delivery_model.pkl")

    prediction = model.predict(X.head(1))

    assert len(prediction) == 1
