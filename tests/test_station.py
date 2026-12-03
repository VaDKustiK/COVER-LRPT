import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace

import pytest

from src import station
from src.geometry_orbit import select_orbit
from src.pass_loader import SATDUMP_SUBDIR, load_pass


@pytest.fixture
def site(decoded_pass, tmp_path):
    path = tmp_path / ".env"
    path.write_text(
        "STATION_ARCHIVE=archive\nSTATION_ARCHIVE_LAYOUT=rosarp\nSTATION_DATABASE=state/db\n"
        "STATION_LAT=50\nSTATION_LON=10\nSTATION_ALT=10\n"
        "STATION_SETTLE_SECONDS=0\nSTATION_INTERVAL_HOURS_59051=72\n"
    )
    cfg = station.Config.read(path)
    _, source = select_orbit(load_pass(decoded_pass), "embedded", allow_nonstandard=True)
    fields = source["interpreted_omm_fields"]
    seeds = [fields, fields | {"NORAD_CAT_ID": 59051}]
    with closing(station.connect(cfg.database, create=True)) as db:
        station.initialize(db, seeds, "fixture", time.time())
    return cfg, fields


def test_operator_revision_checks_and_rollback(site, tmp_path):
    cfg, fields = site
    now = time.time()
    candidate = tmp_path / "candidate.json"
    with closing(station.connect(cfg.database)) as db:
        assert station.active(db, 57166)["active"] == 1
        candidate.write_text(json.dumps(fields | {"MEAN_MOTION": -1}))
        with pytest.raises(ValueError, match="mean motion"):
            station.activate(db, 57166, 1, now, path=candidate)
        candidate.write_text(json.dumps(fields | {"MEAN_MOTION": 14.2}))
        new = station.activate(db, 57166, 1, now, path=candidate)["revision"]
        with pytest.raises(ValueError, match="changed"):
            station.activate(db, 57166, 1, now, path=candidate)
        with pytest.raises(ValueError, match="earlier revision"):
            station.activate(db, 57166, new, now, restore=2)
        result = station.activate(db, 57166, new, now, restore=1)
        assert result["revision"] > new and json.loads(station.active(db, 57166)["fields"]) == fields
        assert station.active(db, 59051)["active"] == 2
        assert db.execute("SELECT COUNT(*) FROM orbit").fetchone()[0] == 4
        with pytest.raises(ValueError, match="already initialized"):
            station.initialize(db, [fields, fields | {"NORAD_CAT_ID": 59051}], "repeat", now)


def test_quiet_input_and_reprocessing_at_cadence(site, decoded_pass, monkeypatch):
    cfg, _ = site
    now = time.time() + 1
    with closing(station.connect(cfg.database)) as db:
        assert station.tick(db, replace(cfg, settle_seconds=300), 57166, now)["state"] == "waiting_for_decoder"

        def changing(folder, satellite):
            (folder / "metadata.json").write_text('{"norad_id":59051}')
            return "rejected_product", {}

        with monkeypatch.context() as m:
            m.setattr(station, "evaluate", changing)
            assert station.tick(db, cfg, 57166, now)["state"] == "waiting_for_decoder"
        assert db.execute("SELECT COUNT(*) FROM evaluation").fetchone()[0] == 0
        assert station.tick(db, cfg, 57166, now)["state"] == "rejected_identity"
        (decoded_pass / "metadata.json").write_text('{"norad_id":57166}')
        assert station.tick(db, cfg, 57166, now + 3600)["state"] == "scheduled"
        assert station.tick(db, cfg, 57166, now + 48 * 3600)["state"] == "rejected_product"
        assert station.tick(db, cfg, 57166, now + 96 * 3600)["state"] == "waiting_for_new_pass"
        assert station.tick(db, cfg, 59051, now)["state"] == "waiting_for_product"
        assert [s["interval_hours"] for s in station.status(db, cfg)] == [48, 72]


def test_killed_worker_and_concurrent_restart(site):
    cfg, _ = site
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import os,sys,time
from pathlib import Path
from src.station import Config,connect,tick
cfg=Config.read(Path(sys.argv[1]))
db=connect(cfg.database)
db.create_function("stop_worker",0,lambda:os._exit(25))
db.execute("CREATE TEMP TRIGGER crash AFTER INSERT ON evaluation BEGIN SELECT stop_worker(); END")
tick(db,cfg,57166,time.time()+1)
""",
            str(cfg.database.parent.parent / ".env"),
        ],
        check=False,
    )
    assert proc.returncode == 25
    with closing(station.connect(cfg.database)) as db:
        assert db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        assert db.execute("SELECT COUNT(*) FROM evaluation").fetchone()[0] == 0
        assert station.active(db, 57166)["forecast_until"] is not None

    def retry(_):
        with closing(station.connect(cfg.database)) as db:
            return station.tick(db, cfg, 57166, time.time() + 1)["state"]

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(retry, range(2))) == ["rejected_product", "scheduled"]
    with closing(station.connect(cfg.database)) as db:
        assert db.execute("SELECT COUNT(*) FROM evaluation").fetchone()[0] == 1


def test_transient_archive_error_preserves_contact(site, tmp_path):
    cfg, _ = site
    with closing(station.connect(cfg.database)) as db:
        with pytest.raises(FileNotFoundError):
            station.tick(db, replace(cfg, archive=tmp_path / "offline"), 57166, time.time())
        assert station.active(db, 57166)["forecast_until"] is not None
        assert db.execute("SELECT COUNT(*) FROM evaluation").fetchone()[0] == 0
        assert station.tick(db, cfg, 57166, time.time() + 1)["state"] == "rejected_product"


def test_station_provenance_without_git(monkeypatch):
    monkeypatch.setenv("PATH", "")
    provenance = station.implementation_record()
    assert provenance["git_head_for_context_only"] is None
    assert "src/station.py" in provenance["files"]


def test_latest_published_pass_ignores_future_and_unfinished_folders(decoded_pass):
    from datetime import UTC, datetime

    from src.timing import aos_from_folder

    archive = decoded_pass.parent
    anchor = aos_from_folder(decoded_pass.name)
    for seconds, published in ((1200, True), (1800, False), (3600, True)):
        stamp = datetime.fromtimestamp(anchor + seconds, UTC)
        folder = archive / f"{int(stamp.timestamp())}_{stamp:%Y%m%dT%H%M%SZ}_57166"
        product = folder / SATDUMP_SUBDIR
        product.mkdir(parents=True)
        if published:
            (product / "product.cbor").write_bytes(b"placeholder")
    selected = station.newest_product(archive, 57166, anchor + 2000)
    assert selected and aos_from_folder(selected.name) == anchor + 1200
    with pytest.raises(ValueError, match="exactly one OMM"):
        station.orbit_from([{"NORAD_CAT_ID": 57166.9}], 57166)


def test_cv_revision_and_snapshot_recovery(site, decoded_pass, monkeypatch):
    cfg, _ = site
    clock = time.time() + 1
    folder = decoded_pass.name

    def measured(*args):
        return "retain_unverified_correction", {"accepted": 4, "orbit_observations": {}}

    def decided(*args):
        return {"validation": {"accepted": True, "candidate": {"delta_rev_day": 0.00005}}}

    monkeypatch.setattr(station, "evaluate", measured)
    monkeypatch.setattr(station.refinement, "decide", decided)
    with closing(station.connect(cfg.database)) as db:
        station.publish(db, cfg)
        previous = json.loads(station.published_path(cfg).read_bytes())
        db.execute("""CREATE TEMP TRIGGER refuse BEFORE INSERT ON evaluation
                      BEGIN SELECT RAISE(ABORT,'cancel'); END""")
        import sqlite3

        with pytest.raises(sqlite3.IntegrityError):
            station.tick(db, cfg, 57166, clock, folder)
        assert station.active(db, 57166)["active"] == 1
        db.execute("DROP TRIGGER refuse")
        done = station.tick(db, cfg, 57166, clock, folder)
        assert done["state"] == "promoted_cv_mean_motion" and done["revision"] == 3 and done["forecast"] is None
        assert db.execute("SELECT revision FROM evaluation").fetchone()[0] == 1
    with closing(station.connect(cfg.database)) as db:
        station.publish(db, cfg)
        fresh = json.loads(station.published_path(cfg).read_bytes())
        assert fresh[1] == previous[1] and fresh[0]["MEAN_MOTION"] == pytest.approx(
            float(previous[0]["MEAN_MOTION"]) + 0.00005
        )
        assert station.tick(db, cfg, 57166, clock + 1, folder)["state"] == "waiting_for_new_pass"
        station.activate(db, 57166, 3, clock + 2, restore=1)
        station.publish(db, cfg)
        assert json.loads(station.published_path(cfg).read_bytes()) == previous
