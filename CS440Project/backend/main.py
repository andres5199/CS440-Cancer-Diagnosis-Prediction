from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import numpy as np
import joblib
import os

app = FastAPI(title="Breast Cancer Risk API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
model = None
scaler = None
metadata = None

def load_model():
    global model, scaler, metadata
    try:
        model = joblib.load(os.path.join(MODEL_DIR, 'bayesian_model.joblib'))
        scaler = joblib.load(os.path.join(MODEL_DIR, 'scaler.joblib'))
        metadata = joblib.load(os.path.join(MODEL_DIR, 'model_metadata.joblib'))
    except Exception as e:
        print(f"Error loading model: {e}")

load_model()

class PredictionRequest(BaseModel):
    radius: float
    texture: float
    perimeter: float

class PredictionResponse(BaseModel):
    classification: str
    confidence: float
    benign_probability: float
    malignant_probability: float

@app.get("/")
def root():
    return {"status": "healthy", "model_loaded": model is not None}

@app.get("/api/metadata")
def get_metadata():
    if metadata is None:
        raise HTTPException(status_code=500, detail="Model metadata not loaded")
    return metadata

@app.post("/api/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    if model is None or scaler is None:
        raise HTTPException(status_code=500, detail="Model not loaded")
    
    input_data = np.array([[request.radius, request.texture, request.perimeter]])
    input_scaled = scaler.transform(input_data)
    
    prediction = model.predict(input_scaled)[0]
    probabilities = model.predict_proba(input_scaled)[0]
    
    benign_prob = float(probabilities[0])
    malignant_prob = float(probabilities[1])
    
    classification = "Benign" if prediction == 0 else "Malignant"
    confidence = max(benign_prob, malignant_prob)
    
    return PredictionResponse(
        classification=classification,
        confidence=confidence,
        benign_probability=benign_prob,
        malignant_probability=malignant_prob
    )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
