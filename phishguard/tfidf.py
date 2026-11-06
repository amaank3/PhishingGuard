from sklearn.feature_extraction.text import TfidfVectorizer


def make_vectorizer():
    return TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=50000,
        strip_accents="unicode",
        sublinear_tf=True,
    )
