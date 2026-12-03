import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from src import station
from src.dataset_audit import input_files
from src.geometry_orbit import select_orbit
from src.pass_loader import load_pass
from src.satdump import GP_COLUMNS, recording_anchor


def test_native_discovery_timing_identity_and_original_image(decoded_pass, tmp_path):
    root = tmp_path / "live"
    native = root / "2026-10-11_07-55_meteor_m2-x_lrpt_137.9 MHz"
    shutil.copytree(decoded_pass / "satdump_output", native)
    later = root / "2026-10-11_08-00_meteor_m2-x_lrpt_137.9 MHz"
    shutil.copytree(native, later)
    (later / "dataset.json").write_text("{")
    other_pipeline = root / "2026-10-11_08-01_meteor_m2-x_hrpt_1700 MHz"
    shutil.copytree(native, other_pipeline)
    assert station.newest_product(root, 57166, recording_anchor(later.name) + 300, "satdump") == native
    loaded = load_pass(native, channels=(2,))
    wrapped = load_pass(decoded_pass, channels=(2,))
    assert loaded.status == "ok" and loaded.identity and loaded.identity.status == "consistent"
    assert "folder" not in loaded.identity.evidence and "metadata" not in loaded.identity.evidence
    assert loaded.images[2].tobytes() == wrapped.images[2].tobytes()
    inputs = input_files(root, loaded)
    assert f"{native.name}/MSU-MR/MSU-MR-2.png" in inputs and len(inputs) == 4
    assert not (native / "metadata.json").exists()
    (native / "dataset.json").write_text(json.dumps({"satellite": "METEOR-M2-4"}))
    conflict = load_pass(native, strict_identity=False)
    assert conflict.identity and conflict.identity.status == "conflict"


def test_satdump_settings_and_feed_follow_active_revision(decoded_pass, tmp_path):
    config = tmp_path / ".env"
    config.write_text(
        'STATION_ARCHIVE="live folder"\nSTATION_ARCHIVE_LAYOUT=satdump\nSTATION_DATABASE="station data/db"\n'
        "STATION_LAT=54\nSTATION_LON=25\nSTATION_ALT=0\n"
    )
    _, source = select_orbit(load_pass(decoded_pass), "embedded", allow_nonstandard=True)
    seed = source["interpreted_omm_fields"]
    seedfile = tmp_path / "seed.json"
    seedfile.write_text(json.dumps([seed, seed | {"NORAD_CAT_ID": 59051}]))
    cmd = [sys.executable, "-m", "src.station", "--env-file", str(config)]

    def call(*args):
        return json.loads(subprocess.check_output([*cmd, *args]))

    call("init", "--omm", str(seedfile))
    fragment = call("satdump-config")
    feed = tmp_path / "station data/db.omms.csv"
    assert fragment["kepler_settings"] == {"urls_to_fetch": [feed.as_uri()], "norads_to_fetch": []}
    assert Path(fragment["satdump_directories"]["live_processing_path"]["value"]) == tmp_path / "live folder"

    def records():
        with feed.open() as stream:
            csv_reader = csv.DictReader(stream)
            assert tuple(csv_reader.fieldnames or ()) == GP_COLUMNS
            return list(csv_reader)

    initial = records()
    seedfile.write_text(json.dumps(seed | {"OBJECT_NAME": "METEOR, M2-3"}))
    invalid = subprocess.run(
        [*cmd, "promote", "--norad", "57166", "--expect-revision", "1", "--omm", str(seedfile)],
        capture_output=True,
        text=True,
    )
    assert invalid.returncode == 1 and "SatDump GP CSV fields" in invalid.stderr
    assert records() == initial
    seedfile.write_text(json.dumps(seed | {"MEAN_MOTION": 14.20}))
    call("promote", "--norad", "57166", "--expect-revision", "1", "--omm", str(seedfile))
    new = records()
    assert new[0]["MEAN_MOTION"] == "14.2" and new[0]["EPOCH"] == initial[0]["EPOCH"]
    assert new[1] == initial[1]
    call("rollback", "--norad", "57166", "--expect-revision", "3", "--to-revision", "1")
    assert records() == initial
    feed.unlink()
    call("satdump-config")
    assert records() == initial


def test_native_named_pass_must_be_immediate_child():
    with pytest.raises(ValueError):
        recording_anchor("2026-10-11_07-55_other/../../example")
