import argparse
import json
from pathlib import Path

import joblib

from phishguard.inference import assess_email


def main():
    parser = argparse.ArgumentParser(description="Analyze email text")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--text")
    source.add_argument("--file")
    parser.add_argument("--model", default="models/baseline.joblib")
    args = parser.parse_args()

    message = args.text if args.text is not None else Path(args.file).read_text(encoding="utf-8")
    model_path = Path(args.model)
    if not model_path.is_file():
        parser.error("Model not found. Train the classifier first.")

    model = joblib.load(model_path)
    print(json.dumps(assess_email(model, message), indent=2))


if __name__ == "__main__":
    main()
