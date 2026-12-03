import json
import re
from datetime import UTC, datetime

from .identity import SUPPORTED_NORADS, satellite_number
from .timing import aos_from_folder

LIVE_FOLDER = re.compile(r"^(\d{4}-\d{2}-\d{2}_\d{2}-\d{2})_meteor_m2(?:-x)?_lrpt(?:_80k)?_[^/]+$")
GP_COLUMNS = (
    "OBJECT_NAME",
    "OBJECT_ID",
    "EPOCH",
    "MEAN_MOTION",
    "ECCENTRICITY",
    "INCLINATION",
    "RA_OF_ASC_NODE",
    "ARG_OF_PERICENTER",
    "MEAN_ANOMALY",
    "EPHEMERIS_TYPE",
    "CLASSIFICATION_TYPE",
    "NORAD_CAT_ID",
    "ELEMENT_SET_NO",
    "REV_AT_EPOCH",
    "BSTAR",
    "MEAN_MOTION_DOT",
    "MEAN_MOTION_DDOT",
)


def recording_anchor(name):
    match = LIVE_FOLDER.fullmatch(name)
    if match:
        return datetime.strptime(match[1], "%Y-%m-%d_%H-%M").replace(tzinfo=UTC).timestamp()
    return aos_from_folder(name)


def decoded_directory(folder):
    return folder if LIVE_FOLDER.fullmatch(folder.name) else folder / "satdump_output"


def live_norad(folder):
    data = json.loads((folder / "dataset.json").read_bytes())
    n = satellite_number(data.get("satellite")) if isinstance(data, dict) else None
    if n not in SUPPORTED_NORADS:
        raise ValueError(f"expected a supported METEOR in {folder.name}/dataset.json")
    return n


def kepler_csv(records):
    """SatDump splits GP CSV on literal commas and indexes the 17 fields by position."""
    rows = [",".join(GP_COLUMNS)]
    for record in records:
        row = [str(record[key]) for key in GP_COLUMNS]
        if any(any(c in field for c in ",\r\n") for field in row):
            raise ValueError("SatDump GP CSV fields cannot contain commas or line breaks")
        rows.append(",".join(row))
    return ("\n".join(rows) + "\n").encode()
