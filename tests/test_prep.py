from scripts.prep_llm_dataset import build


def _write(path, lines):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_label_from_filename_and_comma_recovery(tmp_path):
    # phishing.csv mimics the source corruption: unquoted commas in the text
    # plus a trailing label token that must be stripped.
    _write(tmp_path / "llm-generated" / "phishing.csv", [
        "text,label",
        "Dear user, verify your account, now,1",
        "Urgent, wire funds immediately,1",
    ])
    # legit.csv is well-formed but its internal label is a misleading 1;
    # the ground-truth label must come from the file name, not this column.
    _write(tmp_path / "llm-generated" / "legit.csv", [
        "text,label",
        '"Hi team, see the notes attached.",1',
        '"Lunch at noon tomorrow?",1',
    ])

    out = tmp_path / "out.csv"
    combined = build(tmp_path, out)

    phishing = combined[combined["label"] == 1]["text"].tolist()
    legit = combined[combined["label"] == 0]["text"].tolist()

    assert len(phishing) == 2 and len(legit) == 2
    # trailing ",1" label token stripped, embedded commas preserved
    assert "Dear user, verify your account, now" in phishing
    assert "Urgent, wire funds immediately" in phishing
    # legit rows labeled 0 by filename despite internal label=1
    assert "Hi team, see the notes attached." in legit
