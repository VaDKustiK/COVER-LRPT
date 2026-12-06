import hashlib
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from skyfield.api import EarthSatellite

from .geometry import timescale
from .omm import orbit_from, parse_omm_records

if TYPE_CHECKING:
    from .pass_loader import PassData


def validate_fields(fields: dict[str, Any], norad: int) -> None:
    for key, expected in (
        ("CENTER_NAME", "EARTH"),
        ("REF_FRAME", "TEME"),
        ("TIME_SYSTEM", "UTC"),
        ("MEAN_ELEMENT_THEORY", "SGP4"),
    ):
        if str(fields.get(key, expected)).upper() != expected:
            raise ValueError(f"unsupported OMM {key}; expected {expected}")
    if int(fields["NORAD_CAT_ID"]) != norad:
        raise ValueError("orbit identity disagrees with pass")
    numeric = [
        "MEAN_MOTION",
        "ECCENTRICITY",
        "INCLINATION",
        "RA_OF_ASC_NODE",
        "ARG_OF_PERICENTER",
        "MEAN_ANOMALY",
        "BSTAR",
        "MEAN_MOTION_DOT",
        "MEAN_MOTION_DDOT",
    ]
    if not np.isfinite([float(fields[k]) for k in numeric]).all():
        raise ValueError("orbit fields must be finite")
    if not 0 < float(fields["MEAN_MOTION"]) < 20 or not 0 <= float(fields["ECCENTRICITY"]) < 1:
        raise ValueError("invalid mean motion or eccentricity")
    if not 0 <= float(fields["INCLINATION"]) <= 180:
        raise ValueError("invalid inclination")


def select_orbit(p: PassData, source: str | Path) -> tuple[EarthSatellite, dict[str, Any]]:
    """Load the OMM for this spacecraft and fingerprint the bytes used for propagation."""
    path = Path(source).expanduser()
    payload = path.read_bytes()
    fields = orbit_from(parse_omm_records(payload), p.norad)
    validate_fields(fields, p.norad)
    sat = EarthSatellite.from_omm(timescale(), fields)
    return sat, {
        "source": "explicit_local_omm",
        "file": path.name,
        "fingerprint": {"size_bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()},
        "availability_time_utc": None,
        "interpreted_omm_fields": fields,
        "sgp4_gravity_model": "WGS72",
        "epoch_utc": sat.epoch.utc_iso(places=6),
        "earth_surface": "WGS84 ellipsoid",
    }
