from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import torch
import sys
import os

# Ensure the fedphysics package can be imported
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fedphysics.model import build_model
from fedphysics.utils import load_config

app = FastAPI(
    title="FedPhysics API",
    description="Inference API for the FedPhysics particle classification model.",
    version="1.0.0"
)

# ---------------------------------------------------------
# Global State
# ---------------------------------------------------------
model = None
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------------------------------------------------
# Request/Response Schemas
# ---------------------------------------------------------
class PhysicsEventParams(BaseModel):
    # The UCI HIGGS dataset features 28 kinematic observables
    features: list[float] = Field(
        ...,
        min_length=28,
        max_length=28,
        description="Array of 28 physics observables (pT, eta, phi, mass, etc.)"
    )

class PredictionResponse(BaseModel):
    is_signal: bool
    signal_probability: float
    background_probability: float
    message: str

# ---------------------------------------------------------
# Lifecycle & Endpoints
# ---------------------------------------------------------
@app.on_event("startup")
async def load_model():
    global model
    try:
        # We load the federated global model, falling back to a centralized baseline if needed
        model_path = os.getenv("MODEL_PATH", "results/global_model.pt")
        config_path = os.getenv("CONFIG_PATH", "configs/default.yaml")
        
        cfg = load_config(config_path)
        model = build_model(cfg["model"])
        
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found at {model_path}")
            
        model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
        model.to(device)
        model.eval()
        print(f"Successfully loaded FedPhysics model from {model_path}")
        
    except Exception as e:
        print(f"Failed to load model: {e}")
        # We don't raise here so the API can still reply with 503 Service Unavailable gracefully

@app.get("/health")
async def health_check():
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")
    return {"status": "healthy", "device": str(device)}

@app.post("/predict", response_model=PredictionResponse)
async def predict(event: PhysicsEventParams):
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")
    
    try:
        # Convert input to Tensor
        tensor_input = torch.tensor([event.features], dtype=torch.float32).to(device)
        
        # Forward pass returning probabilities
        probs = model.predict_proba(tensor_input)[0].cpu().numpy()
        
        p_background = float(probs[0])
        p_signal = float(probs[1])
        
        # Binary classification mapping
        is_signal = p_signal > 0.5
        
        return PredictionResponse(
            is_signal=is_signal,
            signal_probability=p_signal,
            background_probability=p_background,
            message="Higgs Boson (Signal) detected" if is_signal else "QCD Multijet (Background) detected"
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference error: {str(e)}")
