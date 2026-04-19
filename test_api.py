import numpy as np
from fastapi.testclient import TestClient
from api.main import app

# Create test client
client = TestClient(app)

def test_all():
    with TestClient(app) as client:
        # Health check
        response = client.get("/health")
        assert response.status_code == 200, f"Health check failed: {response.text}"
        print("Health Check Passed:", response.json())
        
        # Inference
        dummy_features = np.ones(28, dtype=np.float32).tolist()
        response = client.post("/predict", json={"features": dummy_features})
        assert response.status_code == 200, f"Predict failed: {response.text}"
        res_json = response.json()
        print("Inference Passed!")
        print(f"Classification: {'Signal' if res_json['is_signal'] else 'Background'}")
        print(f"Confidence (Signal): {res_json['signal_probability'] * 100:.2f}%")

if __name__ == "__main__":
    print("Starting local API test...")
    test_all()
    print("All tests passed locally! The API is ready to be containerized.")
