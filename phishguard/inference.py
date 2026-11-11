from phishguard.risk import classification_label, risk_label
from phishguard.signals import text_indicators, top_phishing_terms


def combine_email(subject, body):
    subject = subject.strip()
    body = body.strip()
    if not subject and not body:
        return ""
    if subject:
        return f"Subject: {subject}\n\n{body}".strip()
    return body


def assess_email(model, message):
    message = message.strip()
    if not message:
        raise ValueError("Enter an email subject or body.")

    probability = float(model.predict_proba([message])[0, 1])
    return {
        "classification": classification_label(probability),
        "risk": risk_label(probability),
        "probability": round(probability, 4),
        "indicators": text_indicators(message),
        "top_phishing_terms": top_phishing_terms(model, message),
    }
