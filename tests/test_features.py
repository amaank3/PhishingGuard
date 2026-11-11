from phishguard.features import SignalFeatures, make_robust_model


def test_signal_features_counts():
    transformer = SignalFeatures().fit(["seed"])
    features = transformer.transform([
        "urgent: verify your password at https://example.test",
        "lunch tomorrow at noon",
    ])
    assert features.shape == (2, 5)
    # phishing-looking message fires several signals; benign one fires none
    assert features[0].sum() >= 3
    assert features[1].sum() == 0


def test_robust_model_trains_and_predicts():
    messages = [
        "meeting today", "course update", "project planning", "class reminder",
        "discussion schedule", "office hours", "password verify now",
        "urgent account password", "send gift card payment", "verify password immediately",
        "security account suspended", "wire transfer immediately",
    ]
    labels = [0] * 6 + [1] * 6
    model = make_robust_model(min_df=1).fit(messages, labels)
    assert model.predict_proba(["urgent verify your password now"]).shape == (1, 2)
