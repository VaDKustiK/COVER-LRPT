import argparse
import csv
import hashlib
import sqlite3
import sys
import time
from contextlib import closing
from pathlib import Path

from . import fetch_omms, station


def initial_orbits(directory, seed):
    if seed != "auto":
        return station.read_omms(directory / Path(seed).expanduser())
    local = directory / "latest_omms.json"
    try:
        return station.read_omms(local)
    except FileNotFoundError:
        print(f"No local seed at {local}. Downloading initial OMMs for both satellites.", file=sys.stderr)
    records = fetch_omms.download_latest_omms()
    digest = hashlib.sha256(station.encode(records).encode()).hexdigest()
    return records, digest


def main(argv=None, *, prog=None):
    parser = argparse.ArgumentParser(
        prog=prog,
        description=__doc__,
        epilog="Set STATION_LAT, STATION_LON, STATION_ALT and STATION_ARCHIVE in the file. "
        "Set STATION_SEED_OMM to a local OMM JSON path for a fully offline first start.",
    )
    parser.add_argument("--env-file", type=Path, default=Path(".env"), help="station settings (default: ./.env)")
    parser.add_argument("--once", action="store_true", help="run one polling cycle and exit")
    args = parser.parse_args(argv)
    try:
        cfg = station.Config.read(args.env_file)
        with closing(station.connect(cfg.database, create=True)) as db:
            station.initialize_from(
                db,
                lambda: initial_orbits(args.env_file.parent, cfg.seed_omm),
                time.time(),
                require_csv=cfg.archive_layout == "satdump",
                resume=True,
            )
            station.run(db, cfg, args.once)
    except KeyboardInterrupt:
        return
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, OverflowError, sqlite3.Error, csv.Error) as exc:
        parser.exit(1, f"Station startup failed: {exc}\n")
