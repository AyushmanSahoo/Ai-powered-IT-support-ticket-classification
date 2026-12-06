"""
Postman-style test script for the IT Support Ticket Classifier API.

Run with: python -m pytest tests/test_classify.py -v
or import the functions directly.
"""

import sys
import os

# Ensure the api directory is on the path so we can import the FastAPI app
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'api'))

from fastapi.testclient import TestClient
from main import app, pipeline

client = TestClient(app)


def test_health_endpoint():
    """Test the /health endpoint."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is True
    print("✓ /health endpoint works")


def test_classify_internet():
    """Classify: 'My internet connection is not working' -> Network Support"""
    response = client.post(
        "/classify",
        json={"title": "My internet connection is not working"}
    )
    assert response.status_code == 200
    data = response.json()
    print(f"  -> Category: {data['category']}, Confidence: {data['confidence']}")
    assert data["category"] == "Network Support"
    assert data["confidence"] > 0.1  # sanity check


def test_classify_password():
    """Classify: 'I have forgotten my account password' -> Account Support"""
    response = client.post(
        "/classify",
        json={"title": "I have forgotten my account password"}
    )
    assert response.status_code == 200
    data = response.json()
    print(f"  -> Category: {data['category']}, Confidence: {data['confidence']}")
    assert data["category"] == "Account Support"


def test_classify_billing():
    """Classify: 'I was charged twice for my subscription' -> Billing Support"""
    response = client.post(
        "/classify",
        json={"title": "I was charged twice for my subscription"}
    )
    assert response.status_code == 200
    data = response.json()
    print(f"  -> Category: {data['category']}, Confidence: {data['confidence']}")
    assert data["category"] == "Billing Support"


def test_classify_crashing():
    """Classify: 'The application keeps crashing' -> Software Support"""
    response = client.post(
        "/classify",
        json={"title": "The application keeps crashing"}
    )
    assert response.status_code == 200
    data = response.json()
    print(f"  -> Category: {data['category']}, Confidence: {data['confidence']}")
    assert data["category"] == "Software Support"


def test_empty_title():
    """Empty title should return 400."""
    response = client.post("/classify", json={"title": ""})
    assert response.status_code == 400
    print("✓ Empty title correctly rejected")


if __name__ == "__main__":
    print("Running API tests...\n")
    test_health_endpoint()
    test_classify_internet()
    test_classify_password()
    test_classify_billing()
    test_classify_crashing()
    test_empty_title()
    print("\n✅ All tests passed!")