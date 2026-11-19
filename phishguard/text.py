"""Shared email formatting and conservative content fingerprints."""
import hashlib
import unicodedata

MAX_EMAIL_CHARACTERS = 200_000


def combine_email(subject, body):
    subject, body = str(subject or "").strip(), str(body or "").strip()
    if subject:
        return f"Subject: {subject}\n\n{body}".strip()
    return body


def normalized_text(text):
    return "".join(c for c in unicodedata.normalize("NFKC", str(text)).casefold() if c.isalnum())


def fingerprint(text):
    return hashlib.sha256(normalized_text(text).encode("utf-8")).hexdigest()


def file_digest(path):
    with open(path, "rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read_email_file(path):
    from pathlib import Path
    from email import policy
    from email.parser import BytesParser
    path = Path(path)
    if path.suffix.lower() != ".eml":
        return path.read_text(encoding="utf-8")
    message = BytesParser(policy=policy.default).parsebytes(path.read_bytes())
    body = message.get_body(preferencelist=("plain",)) if message.is_multipart() else message
    content = body.get_content() if body is not None and body.get_content_type() == "text/plain" else ""
    return combine_email(str(message.get("Subject", "")), content)
