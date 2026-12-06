import json
from pathlib import Path
from typing import Any

from skyfield.api import EarthSatellite, load

OMM_FILE_PATH = Path(__file__).resolve().parent.parent / "latest_omms.json"
SATELLITE_NAMES = {"METEOR-M2 3", "METEOR-M2 4"}


def parse_omm_records(payload: bytes) -> list[dict[str, Any]]:
    try:
        data = json.loads(payload)
    except ValueError as exc:
        raise ValueError("expected OMM JSON containing a single record or an array of records") from exc
    records = [data] if isinstance(data, dict) else data
    if not isinstance(records, list) or not all(isinstance(r, dict) and "NORAD_CAT_ID" in r for r in records):
        raise ValueError("expected OMM records with NORAD_CAT_ID")
    return records


def orbit_from(records, norad):
    matches = [r for r in records if float(r["NORAD_CAT_ID"]) == norad]
    if len(matches) != 1:
        raise ValueError(f"expected exactly one OMM for {norad}")
    return matches[0]


def load_omm_fields(omm_path: Path = OMM_FILE_PATH) -> dict[str, dict[str, object]]:
    """Load OMM fields from the local JSON file."""
    try:
        records = parse_omm_records(omm_path.read_bytes())
    except FileNotFoundError as error:
        raise FileNotFoundError(
            f"OMM file not found at {omm_path}. Supply a local orbit file or use cover-lrpt fetch-omms."
        ) from error

    by_satellite: dict[str, dict[str, object]] = {}
    for record in records:
        satellite_name = str(record["OBJECT_NAME"])
        if satellite_name in SATELLITE_NAMES:
            by_satellite[satellite_name] = record

    missing = SATELLITE_NAMES - by_satellite.keys()
    if missing:
        missing_names = ", ".join(sorted(missing))
        raise ValueError(f"OMM file is missing: {missing_names}")

    return by_satellite


def load_satellites(omm_path: Path = OMM_FILE_PATH) -> dict[str, EarthSatellite]:
    """Build EarthSatellite objects from latest_omms.json"""
    timescale = load.timescale(builtin=True)
    return {key: EarthSatellite.from_omm(timescale, fields) for key, fields in load_omm_fields(omm_path).items()}
