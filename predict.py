"""Make a fuel-property prediction with a trusted model registry."""
import argparse
import json
from pathlib import Path

from data_utils import TARGETS
from model_registry import MODELS, load_model, predict_inputs, read_registry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", default="results")
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--target", required=True, choices=TARGETS)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--input", help="JSON object with feature names and values")
    inputs.add_argument("--input-file", type=Path, help="Path to a UTF-8 JSON input object")
    parser.add_argument("--limix-checkpoint", type=Path)
    args = parser.parse_args()
    entries = read_registry(args.results)["artifacts"]
    metadata = next((e for e in entries if e["target"] == args.target and e["model"] == args.model), None)
    if metadata is None:
        parser.error("This model has no saved artifact for the selected target")
    try:
        raw = args.input_file.read_text(encoding="utf-8-sig") if args.input_file else args.input
        features = json.loads(raw)
        if not isinstance(features, dict):
            raise ValueError("Prediction input must be a JSON object")
        model = load_model(args.results, metadata, args.limix_checkpoint)
        result = predict_inputs(model, metadata, features)
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
