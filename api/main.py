"""
FastAPI backend for the IT support ticket classifier.

Endpoints:
- POST /classify - classify a ticket title and return the predicted category
- GET /health - health check
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import joblib
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, '..', 'models', 'ticket_classifier.joblib')

# Load the trained pipeline at startup
if not os.path.exists(MODEL_PATH):
    raise RuntimeError(f"Model not found at {MODEL_PATH}. Train the model first.")

pipeline = joblib.load(MODEL_PATH)

app = FastAPI(
    title="IT Support Ticket Classifier",
    description="A simple AI-powered ticket classification service using Naive Bayes + TF-IDF",
    version="1.0.0",
)


# --- Pydantic models for request/response ---

class ClassifyRequest(BaseModel):
    """Request body for ticket classification."""
    title: str = Field(..., description="The text of the IT support ticket title")


class ClassifyResponse(BaseModel):
    """Response body with the predicted category."""
    category: str = Field(..., description="Predicted support category")
    confidence: float = Field(..., description="Classification confidence score")


# --- API Routes ---


@app.get("/health", tags=["health"])
async def health_check():
    """Simple health check endpoint."""
    return {"status": "ok", "model_loaded": pipeline is not None}


@app.post("/classify", response_model=ClassifyResponse, tags=["classification"])
async def classify_ticket(request: ClassifyRequest):
    """
    Classify an IT support ticket title.

    Returns the predicted support category and a confidence score.
    """
    if not request.title or not request.title.strip():
        raise HTTPException(status_code=400, detail="Ticket title must not be empty")

    # Predict class and probabilities
    # MultinomialNB has .predict() and .predict_log_proba()
    try:
        pred = pipeline.predict([request.title])[0]
        # Get confidence as the exponentiated average log probability
        log_probs = pipeline.predict_log_proba([request.title])
        # Get the index for the predicted class
        classes = pipeline.classes_
        if pred in classes:
            idx = list(classes).index(pred)
            # Confidence as probability (0 to 1)
            probs = pipeline.predict_proba([request.title])
            confidence = float(probs[0][idx])
        else:
            confidence = 0.0
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Classification error: {e}")

    return ClassifyResponse(category=str(pred), confidence=round(confidence, 4))