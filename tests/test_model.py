from phishguard.inference import assess_email, combine_email
from phishguard.model import make_model
from phishguard.risk import risk_label
from phishguard.signals import text_indicators


def test_risk_levels():
    assert risk_label(0.1) == "Low"
    assert risk_label(0.5) == "Medium"
    assert risk_label(0.9) == "High"


def test_email_input():
    assert combine_email("Hello", "Welcome") == "Subject: Hello\n\nWelcome"
    assert combine_email("", "Welcome") == "Welcome"
    assert combine_email("", "") == ""


def test_indicators():
    text = "URGENT: verify your password immediately at https://example.test"
    found = text_indicators(text)
    assert "Urgency language" in found
    assert "Credential request" in found
    assert "Contains a link" in found


def test_prediction():
    messages = [
        "meeting today", "course update", "project planning", "class reminder",
        "discussion schedule", "office hours", "password verify now",
        "urgent account password", "send gift card payment", "verify password immediately",
        "security account suspended", "wire transfer immediately",
    ]
    targets = [0] * 6 + [1] * 6
    model = make_model()
    model.fit(messages, targets)
    result = assess_email(model, "Urgent verify your password immediately")
    assert result["classification"] in {"Legitimate", "Phishing"}
    assert 0 <= result["probability"] <= 1
    assert result["risk"] in {"Low", "Medium", "High"}
    assert "Urgency language" in result["indicators"]
