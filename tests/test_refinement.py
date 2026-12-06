import json
import sqlite3

import numpy as np
import pytest

from src.refinement import calibration_settings, decide, fit, policy, updated_fields, validate

FREE = {"mode": "free_per_pass", "measurement_margin_px": 1.0}
BOUND = {"mode": "bounded_camera", "max_camera_shift_px": 0.1, "measurement_margin_px": 1.0}


def pass_data(day, delta, clock=0):
    rng = np.random.default_rng(day)
    a = rng.normal(size=(16, 5))
    b = 40000 * (rng.normal(size=16) + 3 * day * a[:, 0])
    y = b * delta + a[:, 0] * clock
    return {
        "start": day * 86400.0,
        "end": day * 86400.0 + 300,
        "rows": [
            {"base": [0, 0], "pixel": v.tolist(), "rate": r.tolist(), "nuisance": n.tolist()}
            for v, r, n in zip(y.reshape(-1, 2), b.reshape(-1, 2), a.reshape(-1, 2, 5), strict=True)
        ],
    }


@pytest.mark.parametrize("rules", [FREE, BOUND])
def test_multidate_differential_correction_and_clock_control(rules):
    delta = 0.00004
    ordered = [(str(i), pass_data(i, delta)) for i in (1, 2)]
    trial = fit(ordered, rules, 24)
    assert trial["candidate"]["delta_rev_day"] == pytest.approx(delta)
    assert trial["candidate"]["trained_through"] == ordered[-1][1]["end"]
    assert fit(ordered[:1], rules, 24)["candidate"] is None
    camera = [(str(i), pass_data(i, 0, clock=5.0)) for i in (1, 2)]
    assert fit(camera, FREE, 24)["candidate"] is None


def test_calibration_expiry_overlap_and_metadata(tmp_path):
    c = calibration_settings(
        {
            "57166": {
                "source": "external instrument record",
                "from_utc": "2026-10-01T00:00:00Z",
                "until_utc": "2026-10-02T00:00:00Z",
                "max_camera_shift_px": 1,
                "measurement_margin_px": 2,
            }
        }
    )[57166]
    assert policy(57166, {"start": c["from"], "end": c["until"]}, c)["mode"] == "bounded_camera"
    assert policy(57166, {"start": c["from"] - 1, "end": c["until"]}, c)["mode"] == "free_per_pass"
    candidate = {"trained_through": 20, "delta_rev_day": 0.00005}
    assert not validate(tmp_path, None, {"rows": [{}, {}, {}], "start": 20}, candidate, FREE)["accepted"]
    fields = updated_fields(
        {"EPOCH": "2026-10-01T00:00:00", "MEAN_MOTION": "14.1", "CX_X": 10}, candidate, "2026-10-05T00:00:00"
    )
    assert fields["MEAN_MOTION"] == pytest.approx(14.10005) and fields["EPOCH"] == "2026-10-01T00:00:00"
    assert fields["ORIGINATOR"] == "COVER-LRPT" and "CX_X" not in fields


def test_repaired_and_legacy_passes_do_not_enter_fit(tmp_path):
    import json

    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE evaluation(id INTEGER PRIMARY KEY,norad,revision,pass_name,report)")

    def report(day):
        return {
            "reference": {"sha256": "map"},
            "catalog": {"sha256": "catalog"},
            "settings": {"search_radius": 24},
            "orbit_observations": pass_data(day, 0.00004),
        }

    def save(name, payload, revision=1):
        db.execute("INSERT INTO evaluation VALUES(NULL,57166,?,?,?)", (revision, name, json.dumps(payload)))

    for day in (1, 2):
        r = report(day)
        folder = tmp_path / str(day)
        r["refinement"] = decide(db, 57166, 1, folder, None, r, None)
        save(folder.name, r)
    save("2", {"error": "repaired pass rejected"})
    save("legacy", {"points": []})
    save("other_revision", r, revision=2)
    new = decide(db, 57166, 1, tmp_path / "3", None, report(3), None)
    assert new["training"]["training_passes"] == ["1", "3"] and new["validation"] is None
    db.close()


def test_simulation_evaluator_is_separate_from_decoded_images(decoded_pass, tmp_path, omm_file):
    import cbor2
    import cv2

    from src.dataset_audit import json_bytes
    from src.pass_loader import SATDUMP_SUBDIR
    from src.simulate_pass import check, generate

    cbor = decoded_pass / SATDUMP_SUBDIR / "product.cbor"
    data = cbor2.loads(cbor.read_bytes())
    data["projection_cfg"].update(type="normal_single_line", scan_angle=100)
    data["projection_cfg"]["tle"] = {"line1": "obsolete", "line2": "obsolete"}
    data["images"][0]["transform"].update(bx=0, by=0)
    cbor.write_bytes(cbor2.dumps(data))
    fields = json.loads(omm_file.read_bytes())
    seed = tmp_path / "seed.json"
    seed.write_bytes(json_bytes(fields))
    out = tmp_path / "experiment"
    delta = 0.000075
    generate([decoded_pass], seed, out, delta, 0, 0)
    png = out / "products" / decoded_pass.name / SATDUMP_SUBDIR / "MSU-MR-2.png"
    assert "tle" not in cbor2.loads((png.parent / "product.cbor").read_bytes())["projection_cfg"]
    rendered = cv2.imread(str(png), cv2.IMREAD_UNCHANGED)
    assert rendered is not None and rendered.shape == (160, 16)
    assert not (out / "products" / "truth.json").exists()
    published = tmp_path / "published.json"
    published.write_bytes(json_bytes(updated_fields(fields, {"delta_rev_day": delta}, "2026-11-30T00:00:00")))
    scores = check(out, seed, published)["satellites"]["57166"]
    assert scores["published_delta_rev_day"] == pytest.approx(delta)
    assert all(
        r["seed_position_error_km"] > 0.1 and r["published_position_error_km"] < 1e-8
        for r in scores["future_positions"]
    )
    with pytest.raises(ValueError, match="new simulation directory"):
        generate([decoded_pass], seed, out, 0, 0, 0)
