from fastapi.testclient import TestClient
from api import app

client = TestClient(app)


def test_health_endpoint():

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"

def test_predict_rejects_missing_input():

    response = client.post("/predict", json={})
    assert response.status_code == 422