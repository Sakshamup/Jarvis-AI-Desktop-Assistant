from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from .intent_data import norm

MODEL_FILE = Path(__file__).resolve().parent.parent / "data" / "intent_model.joblib"
_model = None


def train(X, y):
    model = Pipeline([
        ("feats", FeatureUnion([
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True)),
            ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True,
                                     token_pattern=r"(?u)\b\w+\b")),
        ])),
        ("clf", LogisticRegression(C=30, max_iter=300)),
    ])
    model.fit(X, y)
    return model


def save_model(model):
    MODEL_FILE.parent.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_FILE)


def load():
    global _model
    if _model is None and MODEL_FILE.exists():
        _model = joblib.load(MODEL_FILE)
    return _model


def classify(text):
    """(intent, confidence) for one sentence; ('other', 0.0) if no model is trained yet."""
    m = load()
    if m is None:
        return "other", 0.0
    p = m.predict_proba([norm(text)])[0]
    i = int(p.argmax())
    return str(m.named_steps["clf"].classes_[i]), float(p[i])