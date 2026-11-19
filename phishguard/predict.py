import argparse
import json
from pathlib import Path


from phishguard.artifacts import load_local_model
from phishguard.inference import assess_email
from phishguard.text import read_email_file


def main():
    parser = argparse.ArgumentParser(description="Analyze email text")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--text")
    source.add_argument("--file")
    parser.add_argument("--model", default="models/selected.joblib" if Path("models/selected.joblib").is_file() else "models/baseline.joblib")
    args = parser.parse_args()

    try:
        message = args.text if args.text is not None else read_email_file(args.file)
    except (OSError, UnicodeError) as error:
        parser.error(f"Could not read email: {error}")
    model_path = Path(args.model)
    if not model_path.is_file():
        parser.error("Model not found. Train the classifier first.")

    try:
        model = load_local_model(model_path)
        result = assess_email(model, message)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
