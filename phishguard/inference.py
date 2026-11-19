from phishguard.risk import classification_label, risk_label
from phishguard.signals import text_indicators, top_phishing_terms


from phishguard.text import combine_email, MAX_EMAIL_CHARACTERS


def assess_email(model, message):
    message = message.strip()
    if not message:
        raise ValueError("Enter an email subject or body.")

    if len(message) > MAX_EMAIL_CHARACTERS:
        raise ValueError(f"Email exceeds the {MAX_EMAIL_CHARACTERS:,}-character limit.")

    probability = float(model.predict_proba([message])[0, 1])
    return {
        "classification": classification_label(probability),
        "calibrated": hasattr(model, "calibrated_classifiers_"),
        "risk": risk_label(probability),
        "probability": round(probability, 4),
        "indicators": text_indicators(message),
        "top_phishing_terms": top_phishing_terms(model, message),
    }
