#!/usr/bin/env python3
"""Check that the inputs for training or evaluation exist."""

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_FILES = {"custom_cnn": "custom_cnn_best.keras", "transfer": "transfer_best.keras"}


def check_run(directory: Path, expected: str) -> list[str]:
    path = directory / "run_config.json"
    try:
        run = json.loads(path.read_text(encoding="utf-8"))
        schema = int(run.get("schema_version", 0))
    except (OSError, ValueError, TypeError, AttributeError) as error:
        return [f"{path}: {error}"]

    errors = []
    required = [directory / "splits.csv"]
    family = run.get("model_type")
    if family not in MODEL_FILES:
        errors.append(f"Unknown model family: {family}")
    else:
        required.append(directory / "models" / MODEL_FILES[family])
        if expected != "any" and family != expected:
            errors.append(f"Expected {expected}, found {family}")

    if schema < 4:
        errors.append(f"Unsupported schema version: {schema}")
    elif schema < 7:
        print("Historical run. Its calibration may use a different inference protocol.")
    else:
        if not run.get("finalized"):
            errors.append("Finalize this run on the validation split first.")
        required.extend([directory / "inference_protocol.json", directory / "postprocessing.json"])
    return errors + [f"Missing {path}" for path in required if not path.is_file()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=["all", "train", "results"], default="all")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--run-name")
    parser.add_argument("--model-family", choices=["any", *MODEL_FILES], default="any")
    args = parser.parse_args()
    errors = []
    if args.target in ("train", "all"):
        data = ROOT / "data"
        if not (data / "HAM10000_metadata.csv").is_file():
            errors.append(f"Missing HAM10000_metadata.csv in {data}")
        for part in (1, 2):
            folder = data / f"HAM10000_images_part_{part}"
            if not any(folder.glob("*.jpg")):
                errors.append(f"No JPEG images in {folder}")
    if args.target in ("results", "all"):
        latest = args.results_dir / "latest_run.txt"
        name = args.run_name
        if not name and latest.is_file():
            name = Path(latest.read_text(encoding="utf-8").strip()).name
        errors.extend(check_run(args.results_dir / (name or ""), args.model_family))
    if errors:
        raise SystemExit("\n".join(errors))
    print("All required files found.")


if __name__ == "__main__":
    main()
