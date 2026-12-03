import argparse
import csv
import json
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

import requests

from .omm import OMM_FILE_PATH, SATELLITE_NAMES

OMM_URL = "https://retlector.eu/active/csv"


def download_latest_omms() -> list[dict[str, str]]:
    """Downloads OMMs for METEOR-M2 3 and METEOR-M2 4"""
    response = requests.get(OMM_URL, timeout=30)
    response.raise_for_status()

    reader = csv.reader(StringIO(response.text))
    columns: list[str] = next(reader, [])
    if "OBJECT_NAME" not in columns:
        raise ValueError("OMM feed is missing the OBJECT_NAME column")
    index = columns.index("OBJECT_NAME")
    records = [
        dict(zip(columns, row, strict=True)) for row in reader if len(row) > index and row[index] in SATELLITE_NAMES
    ]

    found_names = {record["OBJECT_NAME"] for record in records}
    missing_names = SATELLITE_NAMES - found_names
    if missing_names:
        missing = ", ".join(sorted(missing_names))
        raise RuntimeError(f"Retlector response is missing: {missing}")

    return records


def update_omm_file(output: Path = OMM_FILE_PATH) -> None:
    """Updates latest_omms.json with current OMMs"""
    records = download_latest_omms()
    with TemporaryDirectory(dir=output.parent) as directory:
        temporary_path = Path(directory) / "omms.json"
        temporary_path.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
        temporary_path.replace(output)
    print(f"Saved {len(records)} OMM records to {output}")


def main(argv=None, *, prog=None):
    parser = argparse.ArgumentParser(prog=prog, description="Download starting orbits for both METEOR satellites.")
    parser.add_argument(
        "--output", type=Path, default=Path("latest_omms.json"), help="destination (default: ./latest_omms.json)"
    )
    args = parser.parse_args(argv)
    try:
        update_omm_file(args.output)
    except (OSError, RuntimeError, ValueError, csv.Error, requests.RequestException) as exc:
        parser.exit(1, f"Download failed: {exc}\n")
