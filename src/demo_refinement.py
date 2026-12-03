import argparse
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import cbor2
import numpy as np
from sgp4.exporter import export_tle
from skyfield.api import EarthSatellite, wgs84

from .dataset_audit import json_bytes
from .geometry import timescale
from .offline_replay import contacts
from .pass_loader import SATDUMP_SUBDIR
from .simulate_pass import check, generate
from .timing import NOMINAL_PERIOD_S

EPOCH = datetime(2025, 1, 1, tzinfo=UTC)
SITE = (54, 25)


def synthetic_seed(number, node, name):
    return {
        "OBJECT_NAME": name,
        "OBJECT_ID": "",
        "NORAD_CAT_ID": number,
        "EPOCH": EPOCH.replace(tzinfo=None).isoformat(timespec="microseconds"),
        "MEAN_MOTION": 14.23,
        "INCLINATION": 98.6,
        "RA_OF_ASC_NODE": node,
        "ECCENTRICITY": 0.0003,
        "ARG_OF_PERICENTER": 210,
        "MEAN_ANOMALY": 150,
        "BSTAR": 0,
        "MEAN_MOTION_DOT": 0,
        "MEAN_MOTION_DDOT": 0,
        "CLASSIFICATION_TYPE": "U",
        "EPHEMERIS_TYPE": 0,
        "ELEMENT_SET_NO": 1,
        "REV_AT_EPOCH": 0,
    }


def templates(root, seed):
    """Place ideal scans around the highest geometric pass on each of three prescribed days."""
    sat = EarthSatellite.from_omm(timescale(), seed)
    line1, line2 = export_tle(sat.model)
    site = wgs84.latlon(*SITE)
    folders = []
    for day in (1, 2, 5):
        start = EPOCH.timestamp() + day * 86400
        peak = max(contacts(sat, site, start, start + 86400), key=lambda p: p["peak_elevation_deg"])["peak"]
        anchor = int(peak - 380)
        folder = root / f"{anchor}_{datetime.fromtimestamp(anchor, UTC):%Y%m%dT%H%M%SZ}_{seed['NORAD_CAT_ID']}"
        product = folder / SATDUMP_SUBDIR
        product.mkdir(parents=True)
        cfg = {
            "type": "normal_single_line",
            "image_width": 1568,
            "scan_angle": 110.1,
            "interpolate_timestamps": 8,
            "timestamps": (anchor + np.arange(620) * NOMINAL_PERIOD_S).tolist(),
            "tle": {"line1": line1, "line2": line2},
        }
        channel = {
            "abs_index": 1,
            "file": "MSU-MR-2.png",
            "transform": {"type": 2, "ax": 1, "ay": 1, "bx": 0, "by": 0},
        }
        descriptor = {"product_source": seed["OBJECT_NAME"], "images": [channel], "projection_cfg": cfg}
        (product / "product.cbor").write_bytes(cbor2.dumps(descriptor))
        (folder / "metadata.json").write_bytes(json_bytes({"norad_id": seed["NORAD_CAT_ID"]}))
        folders.append(folder)
    return folders


def experiment(output):
    output.mkdir(parents=True, exist_ok=False)
    records = [synthetic_seed(57166, 320, "METEOR-M2 3"), synthetic_seed(59051, 265, "METEOR-M2 4")]
    seeds = output / "artificial-seeds.json"
    seeds.write_bytes(json_bytes(records))
    folders = sorted(f for seed in records for f in templates(output / "templates", seed))
    simulation = output / "simulation"
    generate(folders, seeds, simulation, rate=0.000075, clock=0, roll=0)
    env_file = output / ".env"
    calibration = {
        str(seed["NORAD_CAT_ID"]): {
            "source": "Artificial camera with known exact scan timing and pointing",
            "from_utc": "2025-01-01T00:00:00Z",
            "until_utc": "2025-01-08T00:00:00Z",
            "max_camera_shift_px": 0.1,
            "measurement_margin_px": 1.0,
        }
        for seed in records
    }
    env_file.write_text(
        "STATION_ARCHIVE=simulation/products\nSTATION_ARCHIVE_LAYOUT=rosarp\n"
        "STATION_DATABASE=station.sqlite3\nSTATION_SEED_OMM=artificial-seeds.json\n"
        f"STATION_LAT={SITE[0]}\nSTATION_LON={SITE[1]}\nSTATION_ALT=0\n"
        f"STATION_SETTLE_SECONDS=0\nSTATION_IMAGE_CALIBRATION='{json.dumps(calibration)}'\n"
    )
    station = [sys.executable, "-m", f"{__package__}.station", "--env-file", str(env_file)]
    subprocess.run([*station, "init", "--omm", str(seeds)], check=True, stdout=subprocess.DEVNULL)
    for folder in folders:
        record = json.loads(subprocess.check_output([*station, "process", folder.name]))
        print(folder.name, record["state"], flush=True)
    result = check(simulation, seeds, output / "station.sqlite3.omms.json")
    (output / "future.json").write_bytes(json_bytes(result))
    for n, orbit in result["satellites"].items():
        if not all(p["published_position_error_km"] < p["seed_position_error_km"] for p in orbit["future_positions"]):
            raise ValueError(f"NORAD {n} did not improve at every test horizon. See {output / 'future.json'}")
    return result


def main(argv=None, *, prog=None):
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="new directory for this experiment")
    args = parser.parse_args(argv)
    try:
        payload = experiment(args.output)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"Experiment failed: {exc}\n")
    print(json.dumps(payload["satellites"], indent=2))
