"""
Train a Naive Bayes text classification model for IT support ticket categorization.

Uses:
- Pandas for data loading/preprocessing
- scikit-learn TF-IDF for feature extraction
- Multinomial Naive Bayes for classification
- Joblib for model persistence
"""

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import joblib
import os

DATA_PATH = os.path.join(os.path.dirname(__file__), '..', 'data', 'sample_tickets.csv')
MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'models', 'ticket_classifier.joblib')
VECTORIZER_PATH = os.path.join(os.path.dirname(__file__), '..', 'models', 'tfidf_vectorizer.joblib')


def load_data(path: str) -> pd.DataFrame:
    """Load the sample tickets CSV."""
    df = pd.read_csv(path, encoding='utf-8')
    print(f"Loaded {len(df)} tickets from {path}")
    return df


def build_pipeline() -> Pipeline:
    """Build the scikit-learn pipeline with TF-IDF and Naive Bayes."""
    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(stop_words='english', lowercase=True)),
        ('clf', MultinomialNB(alpha=1.0)),
    ])
    return pipeline


def train_and_evaluate():
    """Train the model, evaluate, and save artifacts."""
    df = load_data(DATA_PATH)

    X = df['title'].astype(str)
    y = df['category']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    # Evaluate
    y_pred = pipeline.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"\nTest set accuracy: {acc:.2%}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, zero_division=0))

    # Save model and vectorizer
    joblib.dump(pipeline, MODEL_PATH)
    print(f"\nModel saved to {MODEL_PATH}")

    # Extract and save the vectorizer separately if needed
    # (joblib.dump handles the full pipeline, but we keep a reference)
    joblib.dump(pipeline.named_steps['tfidf'], VECTORIZER_PATH)
    print(f"Vectorizer saved to {VECTORIZER_PATH}")

    return pipeline


if __name__ == '__main__':
    train_and_evaluate()