from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from phishguard.tfidf import make_vectorizer


def make_model():
    return Pipeline([
        ("tfidf", make_vectorizer()),
        ("classifier", LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42,
        )),
    ])
