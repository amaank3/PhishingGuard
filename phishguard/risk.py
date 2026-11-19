import math


def validate_score(probability):
    if not math.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError("Risk score must be a finite number between 0 and 1.")


def classification_label(probability):
    validate_score(probability)
    return "Phishing" if probability >= 0.5 else "Legitimate"


def risk_label(probability):
    validate_score(probability)
    if probability < 0.35:
        return "Low"
    if probability < 0.75:
        return "Medium"
    return "High"
