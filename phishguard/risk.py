def risk_label(probability):
    if probability < 0.35:
        return "Low"
    if probability < 0.75:
        return "Medium"
    return "High"
