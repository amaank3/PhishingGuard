from scripts.check_overlap import fingerprint, fingerprints


BODY = "Dear customer, your account has been suspended. Please verify your password within 24 hours " * 3


def test_fingerprint_ignores_spacing_capitals_and_punctuation():
    reformatted = BODY.upper().replace(" ", "  ").replace(",", " ,").replace(".", " . ")

    assert fingerprint(BODY) == fingerprint(reformatted)
    assert fingerprint(BODY) != fingerprint("A different email altogether, about the class schedule. " * 4)


def test_fingerprint_skips_emails_too_short_to_compare():
    assert fingerprint("Lunch at noon?") is None


def test_fingerprints_match_an_email_with_or_without_its_subject_line():
    marks = fingerprints(["Account notice\n" + BODY])

    assert fingerprint(BODY) in marks
    assert fingerprint("Account notice " + BODY) in marks
