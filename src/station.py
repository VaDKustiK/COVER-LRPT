import argparse
import hashlib
import json
import math
import os
import sqlite3
import time
from contextlib import closing
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import cbor2
import numpy as np
from dotenv import dotenv_values
from skyfield.api import EarthSatellite, wgs84

from . import refinement
from .coast_match import CATALOG, SETTINGS, measure_landmarks
from .dataset_audit import fingerprint, implementation_record, input_files, orbit_record
from .geometry import MapPredictor, Scanner, observation_times, timescale
from .geometry_orbit import validate_fields
from .identity import SUPPORTED_NORADS
from .pass_loader import load_pass
from .pass_predictor import predict_next_pass
from .satdump import LIVE_FOLDER, decoded_directory, kepler_csv, live_norad, recording_anchor
from .timing import PASS_DIR_RE


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


@dataclass(frozen=True)
class Config:
    archive: Path
    database: Path
    latitude: float
    longitude: float
    altitude_m: float
    intervals: dict[int, float]
    min_peak_deg: float
    poll_seconds: float
    settle_seconds: float
    calibration: dict[int, dict[str, Any]] = field(default_factory=dict)

    archive_layout: str = "satdump"
    seed_omm: str = "auto"

    @classmethod
    def read(cls, path: Path):
        """Load this station's .env and resolve its paths relative to the file."""
        with path.open(encoding="utf-8") as stream:
            env = {key: value for key, value in dotenv_values(stream=stream).items() if value}
        for key in ("STATION_ARCHIVE", "STATION_LAT", "STATION_LON", "STATION_ALT"):
            if not env.get(key):
                raise ValueError(f"set {key} in {path} (see .env.example)")

        def number(key: str, default: float = 0) -> float:
            try:
                return float(env.get(key, default))
            except ValueError as exc:
                raise ValueError(f"expected a number for {key} in {path}") from exc

        archive = (path.parent / Path(env["STATION_ARCHIVE"]).expanduser()).resolve()
        database = (
            path.parent / Path(env.get("STATION_DATABASE") or ".station/station.sqlite3").expanduser()
        ).resolve()
        if database.is_relative_to(archive):
            raise ValueError("keep station state outside the decoded archive")
        layout = env.get("STATION_ARCHIVE_LAYOUT") or "satdump"
        if layout not in ("rosarp", "satdump"):
            raise ValueError("STATION_ARCHIVE_LAYOUT must be rosarp or satdump")
        interval = number("STATION_INTERVAL_HOURS", 48)
        if not math.isfinite(interval) or interval <= 0:
            raise ValueError("STATION_INTERVAL_HOURS must be a positive finite number")
        intervals = {n: number(f"STATION_INTERVAL_HOURS_{n}", interval) for n in SUPPORTED_NORADS}
        lat, lon, height = (number(k) for k in ("STATION_LAT", "STATION_LON", "STATION_ALT"))
        peak = number("STATION_MIN_PEAK_DEG", 30)
        poll = number("STATION_POLL_SECONDS", 60)
        settle = number("STATION_SETTLE_SECONDS", 60)
        if not all(math.isfinite(v) for v in (lat, lon, height, peak, poll, settle, *intervals.values())) or not (
            abs(lat) <= 90
            and abs(lon) <= 180
            and 0 <= peak <= 90
            and poll > 0
            and settle >= 0
            and min(intervals.values()) > 0
        ):
            raise ValueError("invalid station location, elevation threshold or interval")
        return cls(
            archive,
            database,
            lat,
            lon,
            height,
            intervals,
            peak,
            poll,
            settle,
            refinement.calibration_settings(json.loads(env.get("STATION_IMAGE_CALIBRATION") or "{}")),
            layout,
            env.get("STATION_SEED_OMM") or "auto",
        )


def checked_satellite(fields, norad, now, *, require_csv=False):
    validate_fields(fields, norad)
    if require_csv:
        kepler_csv([fields])
    ts = timescale()
    satellite = EarthSatellite.from_omm(ts, fields)
    for instant in (satellite.epoch, ts.from_datetime(datetime.fromtimestamp(now, UTC))):
        state = satellite.at(instant)
        if state.message or not np.isfinite(state.position.km).all():
            raise ValueError(f"SGP4 propagation failed for {norad}: {state.message}")
    return satellite


def orbit_from(records, norad):
    matches = [r for r in records if float(r["NORAD_CAT_ID"]) == norad]
    if len(matches) != 1:
        raise ValueError(f"expected exactly one OMM for {norad}")
    return matches[0]


def read_omms(path):
    data = path.read_bytes()
    records = json.loads(data)
    return (records if isinstance(records, list) else [records]), hashlib.sha256(data).hexdigest()


def connect(path, create=False):
    if create:
        path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path.as_uri() + ("?mode=rwc" if create else "?mode=rw"), uri=True, timeout=30)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys=ON")
    db.execute("PRAGMA synchronous=FULL")
    if not create and db.execute("PRAGMA user_version").fetchone()[0] != 1:
        db.close()
        raise ValueError("initialize a station database first")
    return db


def initialize(db, records, source, now, *, require_csv=False):
    initialize_from(db, lambda: (records, source), now, require_csv=require_csv)


def initialize_from(db, load_seed, now, *, require_csv=False, resume=False):
    """Serialize first startup so concurrent workers only acquire and install one seed pair."""
    with db:
        db.execute("BEGIN IMMEDIATE")
        version = db.execute("PRAGMA user_version").fetchone()[0]
        if resume and version == 1:
            active_ids = db.execute(
                "SELECT s.norad FROM satellite s JOIN orbit o ON s.active=o.revision AND s.norad=o.norad"
            )
            if {row[0] for row in active_ids} != SUPPORTED_NORADS:
                raise ValueError("station database is missing active orbits")
            return
        if version or db.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone():
            raise ValueError("database already initialized or in use")
        records, source = load_seed()
        for n in SUPPORTED_NORADS:
            checked_satellite(orbit_from(records, n), n, now, require_csv=require_csv)
        db.execute("""CREATE TABLE orbit (
            revision INTEGER PRIMARY KEY, norad INTEGER NOT NULL, fields TEXT NOT NULL,
            activated REAL NOT NULL, reason TEXT NOT NULL, source TEXT NOT NULL)""")
        db.execute("""CREATE TABLE satellite (
            norad INTEGER PRIMARY KEY, active INTEGER NOT NULL REFERENCES orbit(revision),
            forecast TEXT, forecast_until REAL, site TEXT)""")
        db.execute("""CREATE TABLE evaluation (
            id INTEGER PRIMARY KEY, norad INTEGER NOT NULL REFERENCES satellite(norad),
            revision INTEGER NOT NULL REFERENCES orbit(revision), evaluated REAL NOT NULL,
            pass_name TEXT NOT NULL, signature TEXT NOT NULL, outcome TEXT NOT NULL, report TEXT NOT NULL)""")
        db.execute("CREATE INDEX evaluation_latest ON evaluation(norad,id DESC)")
        for n in sorted(SUPPORTED_NORADS):
            revision = db.execute(
                "INSERT INTO orbit VALUES(NULL,?,?,?,?,?)", (n, encode(orbit_from(records, n)), now, "seed", source)
            ).lastrowid
            db.execute("INSERT INTO satellite(norad,active) VALUES(?,?)", (n, revision))
        db.execute("PRAGMA user_version=1")


def active(db, n):
    return db.execute(
        "SELECT s.*,o.fields FROM satellite s JOIN orbit o ON o.revision=s.active WHERE s.norad=?", (n,)
    ).fetchone()


def activate(db, n, expected, now, *, path=None, restore=None, require_csv=False):
    """Install an operator-supplied OMM or restore one historical revision, atomically."""
    with db:
        db.execute("BEGIN IMMEDIATE")
        current = active(db, n)
        if current["active"] != expected:
            raise ValueError("active revision changed; check status")
        if path is not None:
            records, source = read_omms(path)
            fields = orbit_from(records, n)
            reason = "operator_promotion"
        else:
            old = db.execute("SELECT fields FROM orbit WHERE revision=? AND norad=?", (restore, n)).fetchone()
            if old is None or restore >= expected:
                raise ValueError("select an earlier revision for this satellite")
            fields = json.loads(old["fields"])
            source = f"revision:{restore}"
            reason = "operator_rollback"
        checked_satellite(fields, n, now, require_csv=require_csv)
        payload = encode(fields)
        if payload == current["fields"]:
            raise ValueError("selected OMM is already active")
        revision = db.execute("INSERT INTO orbit VALUES(NULL,?,?,?,?,?)", (n, payload, now, reason, source)).lastrowid
        db.execute("UPDATE satellite SET active=?,forecast=NULL,forecast_until=NULL WHERE norad=?", (revision, n))
    return {"norad": n, "revision": revision, "reason": reason}


def forecast(cfg, satellite, now):
    ts = timescale()
    start = ts.from_datetime(datetime.fromtimestamp(now, UTC))
    contact = predict_next_pass(
        satellite, wgs84.latlon(cfg.latitude, cfg.longitude, cfg.altitude_m), start, start + 1, cfg.min_peak_deg, 0
    )
    if contact is None:
        return None, now + 3600
    rise, end, peak = contact
    return {
        "rise_utc": rise.utc_iso(places=3),
        "set_utc": end.utc_iso(places=3),
        "peak_deg": float(peak),
    }, end.utc_datetime().timestamp()


def pass_norad(folder, layout):
    if layout == "satdump" and LIVE_FOLDER.fullmatch(folder.name):
        return live_norad(folder)
    if layout == "rosarp" and (match := PASS_DIR_RE.fullmatch(folder.name)):
        return int(match[3])
    raise ValueError(f"unexpected {layout} pass folder: {folder.name}")


def newest_product(archive, n, now, layout="rosarp"):
    pattern = LIVE_FOLDER if layout == "satdump" else PASS_DIR_RE
    candidates = []
    for folder in archive.iterdir():
        match = pattern.fullmatch(folder.name)
        if not match or (layout == "rosarp" and int(match[3]) != n):
            continue
        try:
            anchor = recording_anchor(folder.name)
        except ValueError:
            continue
        if anchor <= now and (decoded_directory(folder) / "MSU-MR/product.cbor").is_file():
            candidates.append((anchor, folder))
    for _, folder in sorted(candidates, reverse=True):
        try:
            if pass_norad(folder, layout) == n:
                return folder
        except FileNotFoundError, ValueError:
            continue  # A different satellite or a dataset still being written.
    return None


def product_signature(folder):
    """Watch the product, channel images and optional sidecars while the decoder publishes."""
    product = decoded_directory(folder) / "MSU-MR"
    paths = [
        folder / "metadata.json",
        product.parent / "dataset.json",
        product.parent / "telemetry.json",
        product / "product.cbor",
        *sorted(p for p in product.rglob("*") if p.suffix.lower() == ".png" and p.is_file()),
    ]
    stamps = []
    for path in paths:
        try:
            stat = path.stat()
        except FileNotFoundError:
            continue
        stamps.append((str(path.relative_to(folder)), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))
    return hashlib.sha256(encode(stamps).encode()).hexdigest(), max((max(s[2], s[3]) / 1e9 for s in stamps), default=0)


def evaluate(folder, satellite):
    try:
        p = load_pass(folder, channels=(2,), strict_identity=False)
        if p.identity is None or p.identity.status != "consistent" or p.norad != satellite.model.satnum:
            return "rejected_identity", {
                "identity": asdict(p.identity) if p.identity else None,
                "expected_norad": satellite.model.satnum,
                "inputs": input_files(folder.parent, p),
            }
        if p.status != "ok" or 2 not in p.images:
            return "rejected_product", {
                "timing": p.status,
                "channels": p.channels_available,
                "inputs": input_files(folder.parent, p),
            }
        model = MapPredictor(satellite, observation_times(p, "fitted"), Scanner.from_pass(p))
    except (cbor2.CBORDecodeError, ValueError, KeyError, TypeError, IndexError, AttributeError, EOFError) as exc:
        return "rejected_product", {
            "error": str(exc),
            "product": fingerprint(decoded_directory(folder) / "MSU-MR/product.cbor"),
        }
    points, meta, coords = measure_landmarks(p, model, CATALOG)
    accepted = sum(point["accepted"] for point in points)
    return ("retain_unverified_correction" if accepted else "rejected_no_matches"), {
        "accepted": accepted,
        "points": points,
        "orbit_observations": refinement.observations(model, p.usable_lines((2,)), points, coords),
        "inputs": input_files(folder.parent, p),
        "reference": meta["asset"],
        "catalog": fingerprint(CATALOG),
        "settings": asdict(SETTINGS),
        "implementation": implementation_record(),
        "timing": "fitted",
        "channel": 2,
        "decoder_orbit": orbit_record(p),
    }


def tick(db, cfg, n, now, pass_name=None):
    """Serialize one satellite cycle. Killing a worker leaves its unfinished pass retryable."""
    with db:
        db.execute("BEGIN IMMEDIATE")
        current = active(db, n)
        fields = json.loads(current["fields"])
        site = encode([cfg.latitude, cfg.longitude, cfg.altitude_m, cfg.min_peak_deg])
        sat = EarthSatellite.from_omm(timescale(), fields)
        if current["site"] != site or (current["forecast_until"] or 0) <= now:
            prediction, expires = forecast(cfg, sat, now)
            db.execute(
                "UPDATE satellite SET forecast=?,forecast_until=?,site=? WHERE norad=?",
                (encode(prediction), expires, site, n),
            )
        else:
            prediction = json.loads(current["forecast"])
        result = {"norad": n, "revision": current["active"], "forecast": prediction}

    with db:
        db.execute("BEGIN IMMEDIATE")
        if active(db, n)["active"] != current["active"]:
            return {"norad": n, "state": "orbit_changed_retry"}
        previous = db.execute(
            "SELECT evaluated,pass_name,signature FROM evaluation WHERE norad=? ORDER BY id DESC LIMIT 1", (n,)
        ).fetchone()
        if previous:
            due = previous["evaluated"] + cfg.intervals[n] * 3600
            if pass_name is None and now < due:
                return result | {"state": "scheduled", "due_utc": datetime.fromtimestamp(due, UTC).isoformat()}
        if pass_name is None:
            folder = newest_product(cfg.archive, n, now, cfg.archive_layout)
        else:
            anchor = recording_anchor(pass_name)
            folder = cfg.archive / pass_name
            if anchor > now or pass_norad(folder, cfg.archive_layout) != n:
                raise ValueError("expected a past pass for this satellite")
            if not (decoded_directory(folder) / "MSU-MR/product.cbor").is_file():
                raise ValueError(f"missing decoded pass {pass_name}")
            if previous and anchor < recording_anchor(previous["pass_name"]):
                raise ValueError("process passes in recording order; use a fresh station for a retrospective run")
        if folder is None or (previous and recording_anchor(folder.name) < recording_anchor(previous["pass_name"])):
            return result | {"state": "waiting_for_product"}
        signature, modified = product_signature(folder)
        if now - modified < cfg.settle_seconds:
            return result | {"state": "waiting_for_decoder", "pass": folder.name}
        if previous and (previous["pass_name"], previous["signature"]) == (folder.name, signature):
            return result | {"state": "waiting_for_new_pass"}
        outcome, report = evaluate(folder, sat)
        candidate_fields = None
        if "orbit_observations" in report:
            decision = refinement.decide(db, n, current["active"], folder, sat, report, cfg.calibration.get(n))
            report["refinement"] = decision
            proposed = (decision.get("training") or {}).get("candidate")
            if proposed:
                decision["candidate_omm"] = refinement.updated_fields(
                    fields, proposed, datetime.fromtimestamp(now, UTC).replace(tzinfo=None).isoformat()
                )
            validation = decision["validation"]
            if validation and validation["accepted"]:
                candidate_fields = refinement.updated_fields(
                    fields, validation["candidate"], datetime.fromtimestamp(now, UTC).replace(tzinfo=None).isoformat()
                )
                try:
                    checked_satellite(candidate_fields, n, now, require_csv=cfg.archive_layout == "satdump")
                except (ValueError, OverflowError) as exc:
                    decision["reason"] = "candidate_propagation_failed"
                    decision["propagation_error"] = str(exc)
                    candidate_fields = None
        if signature != product_signature(folder)[0]:
            return result | {"state": "waiting_for_decoder", "pass": folder.name}
        if candidate_fields is not None:
            outcome = "promoted_cv_mean_motion"
            new_revision = db.execute(
                "INSERT INTO orbit VALUES(NULL,?,?,?,?,?)",
                (n, encode(candidate_fields), now, outcome, "validation:" + folder.name),
            ).lastrowid
            db.execute(
                "UPDATE satellite SET active=?,forecast=NULL,forecast_until=NULL WHERE norad=?", (new_revision, n)
            )
            report["refinement"]["published_revision"] = new_revision
            result.update(previous_revision=current["active"], revision=new_revision, forecast=None)
        db.execute(
            "INSERT INTO evaluation VALUES(NULL,?,?,?,?,?,?,?)",
            (n, current["active"], now, folder.name, signature, outcome, encode(report)),
        )
        return result | {"state": outcome, "pass": folder.name, "accepted": report.get("accepted", 0)}


def status(db, cfg):
    result = []
    for n in sorted(SUPPORTED_NORADS):
        state = active(db, n)
        last = db.execute(
            "SELECT evaluated,pass_name,revision,outcome FROM evaluation WHERE norad=? ORDER BY id DESC LIMIT 1", (n,)
        ).fetchone()
        history = db.execute(
            "SELECT revision,activated,reason,source FROM orbit WHERE norad=? ORDER BY revision", (n,)
        )
        result.append(
            {
                "norad": n,
                "active_revision": state["active"],
                "epoch": json.loads(state["fields"])["EPOCH"],
                "interval_hours": cfg.intervals[n],
                "forecast": json.loads(state["forecast"] or "null"),
                "forecast_valid_until": state["forecast_until"],
                "last_evaluation": dict(last) if last else None,
                "revisions": [dict(r) for r in history],
            }
        )
    return result


def analysis(db, n):
    """Chronological, compact record of trials, including passes that supplied no fit."""
    history = []
    for row in db.execute(
        "SELECT id,evaluated,revision,pass_name,outcome,report FROM evaluation WHERE norad=? ORDER BY id", (n,)
    ):
        report = json.loads(row["report"])
        decision = report.get("refinement") or {}
        training = decision.get("training") or {}
        validation = decision.get("validation")
        history.append(
            {
                "evaluation": row["id"],
                "evaluated_utc": datetime.fromtimestamp(row["evaluated"], UTC).isoformat(),
                "pass": row["pass_name"],
                "seed_revision": row["revision"],
                "outcome": row["outcome"],
                "accepted_matches": report.get("accepted", 0),
                "supported_matches": len(report.get("orbit_observations", {}).get("rows", [])),
                "decision": decision.get("reason", row["outcome"]),
                "context": decision.get("context"),
                "training": training,
                "validation": validation,
                "published_revision": decision.get("published_revision"),
            }
        )
    return {"norad": n, "evaluations": history}


def published_path(cfg):
    return cfg.database.with_name(cfg.database.name + ".omms.json")


def publish(db, cfg):
    """Reconcile the public OMM snapshot after a commit or an interrupted publication."""
    target = published_path(cfg)
    with db:
        db.execute("BEGIN IMMEDIATE")
        fields = [
            json.loads(r[0])
            for r in db.execute("SELECT fields FROM satellite JOIN orbit ON active=revision ORDER BY satellite.norad")
        ]
        payload = (json.dumps(fields, indent=2, allow_nan=False) + "\n").encode()
        if cfg.archive_layout == "satdump":
            write_snapshot(target.with_suffix(".csv"), kepler_csv(fields))
        write_snapshot(target, payload)


def write_snapshot(target, payload):
    if target.exists() and target.read_bytes() == payload:
        return
    with NamedTemporaryFile(dir=target.parent, prefix=target.name + ".", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)
    directory = os.open(target.parent, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def run(db, cfg, once):
    previous = {}
    while True:
        errors = []
        for n in sorted(SUPPORTED_NORADS):
            try:
                publish(db, cfg)
                record = tick(db, cfg, n, time.time())
                if record["state"] == "promoted_cv_mean_motion":
                    publish(db, cfg)
            except (OSError, sqlite3.OperationalError, ValueError) as exc:
                record = {"norad": n, "state": "retry", "reason": str(exc)}
                errors.append(str(exc))
            if once or previous.get(n) != record:
                print(encode(record), flush=True)
            previous[n] = record
        if once:
            if errors:
                raise ValueError("; ".join(errors))
            return
        time.sleep(cfg.poll_seconds)


def main(argv=None, *, prog=None):
    parser = argparse.ArgumentParser(prog=prog, description="Run a station operation or inspect its saved results.")
    parser.add_argument("--env-file", type=Path, default=Path(".env"), help="station settings (default: ./.env)")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("init", help="initialize the station database from two seed OMMs").add_argument(
        "--omm", type=Path, required=True, help="JSON file containing one initial OMM for each satellite"
    )
    commands.add_parser("run", help="poll for decoded passes and evaluate orbit updates").add_argument(
        "--once", action="store_true", help="run one polling cycle and exit"
    )
    commands.add_parser("process", help="process one named decoded pass now, in recording order").add_argument(
        "pass_name", help="decoded pass folder name inside the configured archive"
    )
    commands.add_parser("analysis", help="export the chronological fitting and validation record").add_argument(
        "--norad", type=int, choices=sorted(SUPPORTED_NORADS), required=True
    )
    commands.add_parser("satdump-config", help="print settings to merge into a dedicated SatDump profile")
    commands.add_parser("status", help="show schedules and active orbit revisions")
    commands.add_parser("export", help="print the active OMMs as a JSON array")
    for command, description in (
        ("report", "show the evaluation report for a satellite or named pass"),
        ("promote", "activate an operator-supplied OMM"),
        ("rollback", "restore a previous orbit revision"),
    ):
        sub = commands.add_parser(command, help=description)
        sub.add_argument("--norad", type=int, choices=sorted(SUPPORTED_NORADS), required=True)
        if command == "report":
            sub.add_argument("--pass-name", help="show the latest evaluation of this pass")
        else:
            sub.add_argument("--expect-revision", type=int, required=True)
        if command == "promote":
            sub.add_argument("--omm", type=Path, required=True)
        if command == "rollback":
            sub.add_argument("--to-revision", type=int, required=True)
    args = parser.parse_args(argv)
    try:
        cfg = Config.read(args.env_file)
        with closing(connect(cfg.database, args.command == "init")) as db:
            if args.command == "init":
                records, source = read_omms(args.omm)
                initialize(db, records, source, time.time(), require_csv=cfg.archive_layout == "satdump")
                result = status(db, cfg)
            elif args.command == "run":
                run(db, cfg, args.once)
                return
            elif args.command == "process":
                recording_anchor(args.pass_name)
                n = pass_norad(cfg.archive / args.pass_name, cfg.archive_layout)
                if n not in SUPPORTED_NORADS:
                    raise ValueError("unsupported satellite")
                result = tick(db, cfg, n, time.time(), args.pass_name)
            elif args.command == "analysis":
                result = analysis(db, args.norad)
            elif args.command == "satdump-config":
                if cfg.archive_layout != "satdump":
                    raise ValueError("set STATION_ARCHIVE_LAYOUT=satdump for native integration")
                publish(db, cfg)
                result = {
                    "satdump_directories": {"live_processing_path": {"value": str(cfg.archive)}},
                    "satdump_general": {
                        "qth_lat": {"value": cfg.latitude},
                        "qth_lon": {"value": cfg.longitude},
                        "qth_alt": {"value": cfg.altitude_m},
                        "kepler_update_interval": {"value": "4 hours"},
                        "tle_space_track_login": {"value": ""},
                        "tle_space_track_password": {"value": ""},
                    },
                    "kepler_settings": {
                        "urls_to_fetch": [published_path(cfg).with_suffix(".csv").as_uri()],
                        "norads_to_fetch": [],
                    },
                }
            elif args.command == "status":
                db.execute("BEGIN")
                result = status(db, cfg)
            elif args.command == "export":
                result = [
                    json.loads(row[0])
                    for row in db.execute(
                        "SELECT fields FROM satellite JOIN orbit ON active=revision ORDER BY satellite.norad"
                    )
                ]
            elif args.command == "report":
                row = db.execute(
                    "SELECT * FROM evaluation WHERE norad=? AND (? IS NULL OR pass_name=?) ORDER BY id DESC LIMIT 1",
                    (args.norad, args.pass_name, args.pass_name),
                ).fetchone()
                result = (dict(row) | {"report": json.loads(row["report"])}) if row else None
            else:
                result = activate(
                    db,
                    args.norad,
                    args.expect_revision,
                    time.time(),
                    require_csv=cfg.archive_layout == "satdump",
                    path=getattr(args, "omm", None),
                    restore=getattr(args, "to_revision", None),
                )
            if args.command in ("init", "promote", "rollback", "process"):
                publish(db, cfg)
            print(json.dumps(result, indent=2, allow_nan=False))
    except KeyboardInterrupt:
        return
    except (OSError, ValueError, KeyError, TypeError, OverflowError, sqlite3.Error) as exc:
        parser.exit(1, f"Station failed: {exc}\n")


if __name__ == "__main__":
    main()
