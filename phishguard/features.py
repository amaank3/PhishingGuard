"""An alternate model that leans less on exact wording.

The baseline uses word TF-IDF, which picks up the vocabulary of its training
data and does not carry over well to new writing styles. This version adds
character n-grams, which hold up better against spelling and token changes, and
counts of the phishing signals from phishguard.signals (urgency, credential
requests, links, and so on), which go after intent rather than specific words.
"""

import re

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import MaxAbsScaler

from phishguard.signals import SIGNALS


class SignalFeatures(BaseEstimator, TransformerMixin):
    """Count how many times each handcrafted phishing signal fires per message."""

    def fit(self, X, y=None):
        self._patterns = [re.compile(pattern, re.IGNORECASE) for pattern, _ in SIGNALS]
        return self

    def transform(self, X):
        return np.asarray(
            [[len(pattern.findall(str(text))) for pattern in self._patterns] for text in X],
            dtype=float,
        )

    def get_feature_names_out(self, input_features=None):
        return np.array([label for _, label in SIGNALS])


def make_robust_model(min_df=5, include_char=True, include_signals=True):
    word = TfidfVectorizer(
        ngram_range=(1, 2), max_features=50000, strip_accents="unicode",
        sublinear_tf=True, min_df=min_df,
    )
    char = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 5), max_features=50000,
        strip_accents="unicode", sublinear_tf=True, min_df=min_df,
    )
    signals = Pipeline([("counts", SignalFeatures()), ("scale", MaxAbsScaler())])
    blocks = [("word", word)]
    if include_char:
        blocks.append(("char", char))
    if include_signals:
        blocks.append(("signals", signals))
    features = FeatureUnion(blocks)
    return Pipeline([
        ("features", features),
        ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
    ])
