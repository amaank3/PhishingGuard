def classification_label(probability):
    return "Phishing" if probability >= 0.5 else "Legitimate"


def risk_label(probability):
    if probability < 0.35:
        return "Low"
    if probability < 0.75:
        return "Medium"
    return "High"
