import json
from datetime import UTC, datetime

import numpy as np
import pytest

from src.dataset_audit import json_bytes
from src.geometry_orbit import select_orbit
from src.offline_replay import HOUR, associate, issue, score, timing_score
from src.pass_loader import load_pass
from src.timing import aos_from_folder


def test_forecast_freezes_earlier_state_and_uses_real_leads(decoded_pass, tmp_path, omm_file):
    p = load_pass(decoded_pass)
    _, seed = select_orbit(p, omm_file)
    trial = tmp_path / "trial.json"
    trial.write_bytes(
        json_bytes(
            {
                "operational_update": False,
                "satellites": {
                    "57166": {
                        "seed": seed,
                        "seed_pass": p.name,
                        "passes": [{"pass_name": p.name, "reviewed": {"supported": 2, "clock_trained_s": -1.5}}],
                    }
                },
            }
        )
    )
    before = datetime.fromtimestamp(p.aos + 1199, UTC)
    with pytest.raises(ValueError, match="precede"):
        issue(trial, before, 1, 48, (50, 10, 0))
    origin = datetime.fromtimestamp(p.aos + 1201, UTC)
    with pytest.raises(ValueError, match="timezone"):
        issue(trial, origin.replace(tzinfo=None), 1, 48, (50, 10, 0))
    report = issue(trial, origin, 2, 48, (50, 10, 0))
    assert len(report["forecasts"]) == 6
    assert report["states"]["57166"]["clock_s"] == -1.5
    rows = [e for w in report["forecasts"] for e in w["contacts"]]
    assert rows
    for w in report["forecasts"]:
        assert w["decision"] == "retain_seed"
        for e in w["contacts"]:
            assert e["rise"] < e["peak"] < e["set"]
            assert w["start"] <= e["peak"] < w["end"]
            assert w["horizon_hours"] - 6 <= e["lead_hours"] < w["horizon_hours"] + 6
    # The second 24-hour forecast and the first 72-hour forecast cover the same UTC window.
    assert [e["peak"] for e in report["forecasts"][2]["contacts"]] == [
        e["peak"] for e in report["forecasts"][3]["contacts"]
    ]

    old = json.loads(trial.read_bytes())
    old["satellites"]["57166"]["seed"]["source"] = "embedded_decoder_tle"
    trial.write_bytes(json_bytes(old))
    with pytest.raises(ValueError, match="explicit local OMM"):
        issue(trial, origin, 1, 48, (50, 10, 0))


def test_score_keeps_failures_ignores_future_elements_and_obeys_boundaries(decoded_pass, tmp_path):
    archive = decoded_pass.parent
    t = aos_from_folder(decoded_pass.name)

    def name(delta):
        dt = datetime.fromtimestamp(t + delta, UTC)
        return f"{int(t + delta)}_{dt:%Y%m%dT%H%M%SZ}_57166"

    end_name = name(4 * HOUR)
    (archive / end_name).mkdir()
    bad = name(2 * HOUR)
    (archive / bad).mkdir()
    event = {"rise": t + 101, "peak": t + 110, "set": t + 120}

    def window(lo, hi, contacts):
        return {
            "norad": "57166",
            "issued_at": t - 24 * HOUR,
            "horizon_hours": 24,
            "start": lo,
            "end": hi,
            "contacts": contacts,
        }

    stored = {
        "schema_version": 1,
        "policy": "retain_seed",
        "states": {"57166": {"clock_s": 1.5}},
        "forecasts": [
            window(t, t + 4 * HOUR, [event, {"rise": t + 3 * HOUR, "peak": t + 3 * HOUR + 1, "set": t + 3 * HOUR + 2}])
        ],
    }
    forecast = tmp_path / "forecast.json"
    forecast.write_bytes(json_bytes(stored))
    report = score(archive, forecast, None, None)
    records = report["observations"]
    assert records[bad]["status"] == "unreadable_product" and end_name not in records
    assert records[decoded_pass.name]["status"] == "ok"
    assert all(not path.endswith(".png") for path in records[decoded_pass.name]["files"])
    w = report["windows"][0]
    assert w["archive_count"] == 2 and w["unassociated_recordings"] == [bad]
    result, missing = w["results"]
    assert result["fixed"] == result["retain"] and result["fixed"]["groups"] == 19
    assert result["clock"]["first_after_rise_s"] - result["fixed"]["first_after_rise_s"] == pytest.approx(1.5)
    assert missing["association"] == "no_archive_record" and missing["fixed"] is None
    assert report["summary"][0]["timed_contacts"] == 1
    assert json.loads(json_bytes(report)) == report
    changed = json.loads((decoded_pass / "metadata.json").read_bytes())
    changed["norad_id"] = 59051
    (decoded_pass / "metadata.json").write_text(json.dumps(changed))
    after = score(archive, forecast, None, None)
    assert after["observations"][decoded_pass.name]["status"] == "conflict"
    assert after["windows"][0]["results"][0]["fixed"] is None
    assert after["summary"][0]["fixed_group_coverage"] is None
    assert forecast.read_bytes() == json_bytes(stored)


def test_ambiguous_associations_and_unavailable_clock(decoded_pass):
    name = decoded_pass.name
    anchor = aos_from_folder(name)
    assert associate([{"peak": anchor}, {"peak": anchor + 10}], [name]) == [("ambiguous", None)] * 2
    assert timing_score(np.array([1.0, 2.0]), {"rise": 1, "set": 2}, 0)["inside"] == 2
    assert timing_score(np.array([1.0, 2.0]), {"rise": 1, "set": 2}, None) is None


def test_optional_image_clock_and_same_run_comparison(monkeypatch):
    from types import SimpleNamespace

    from src import offline_replay

    p = SimpleNamespace(usable_lines=lambda channels: np.array([True, True, False, True, True, True]))
    model = SimpleNamespace(times=np.arange(6), satellite=None, scanner=None)
    points = [
        {"vertex": 42, "accepted": True, "predicted_pixel": [2.0, 0.5], "measured_pixel": [5.0, 0.5]},
        {"vertex": 43, "accepted": True, "predicted_pixel": [1.0, 3.0], "measured_pixel": [1.0, 4.0]},
    ]
    monkeypatch.setattr(offline_replay, "measure_landmarks", lambda *args: (points, {"asset": {}}, np.zeros((2, 2))))

    def shifted(*args):
        return SimpleNamespace(geo_to_pixel=lambda *args: np.array([[3.0, 0.5], [1.0, 1.0]]))

    monkeypatch.setattr(offline_replay, "MapPredictor", shifted)
    single = offline_replay.image_score(p, model, None, None)
    assert single["fixed_supported"] == 2 and single["fixed_all_supported_rms_px"] == pytest.approx(np.sqrt(5))
    assert single["clock_rms_px"] is None and not single["common"]
    pair = offline_replay.image_score(p, model, 1.0, None)
    assert pair["fixed_supported"] == 2 and pair["common"] == 1
    assert pair["fixed_rms_px"] == pair["retain_rms_px"] == 3 and pair["clock_rms_px"] == 2
