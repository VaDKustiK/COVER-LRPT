import json
import shutil
from datetime import UTC, datetime

import cbor2
import cv2
import numpy as np
import pytest

from src.dataset_audit import input_files
from src.orbit_trial import INJECTION, RATE, conditioning, run, scalar_correction, supported_run
from src.pass_loader import load_pass


def test_rate_absorbed_by_nuisance_and_no_data():
    nuisance = np.eye(6, 5).reshape(3, 2, 5)
    rate = nuisance[:, :, 0] - nuisance[:, :, 3]
    result = conditioning(rate, nuisance)
    assert result["remaining_signal_rms_px"] < 1e-12
    assert result["normalized_joint_condition"] is None
    assert result["remaining_coordinate_dof"] == 1
    assert scalar_correction(rate, 0.002 * rate) == pytest.approx(0.002)
    assert scalar_correction(rate * 0, rate) is None
    assert conditioning(rate[:0], nuisance[:0]) is None
    np.testing.assert_array_equal(
        supported_run(np.array([[1, -1], [1, 0.5], [2, 1.1], [1, 3], [1, np.nan]]), np.array([1, 1, 0, 1], bool)),
        [0, 1, 0, 2, 0],
    )


def test_trial_uses_first_orbit_only_and_scores_future_pass(decoded_pass, tmp_path):
    archive = decoded_pass.parent
    start = int(decoded_pass.name.split("_")[0])
    rows = []
    for day in (0, 1):
        anchor = start + day * 86400
        stamp = datetime.fromtimestamp(anchor, UTC).strftime("%Y%m%dT%H%M%SZ")
        folder = archive / f"{anchor}_{stamp}_57166"
        if day:
            shutil.copytree(decoded_pass, folder)
        product_dir = folder / "satdump_output/MSU-MR"
        path = product_dir / "product.cbor"
        product = cbor2.loads(path.read_bytes())
        cfg = product["projection_cfg"]
        cfg.update(
            type="normal_single_line",
            scan_angle=110.1,
            interpolate_timestamps_scantime=0.2,
            image_width=512,
            timestamps=(anchor + 100 + np.arange(60) * 1.23114).tolist(),
        )
        product["images"][0]["transform"].update(bx=0, by=0)
        if day:
            # Identity remains visible, but attempting to initialize from this later orbit would fail.
            cfg["tle"]["line2"] = "2 57166"
        path.write_bytes(cbor2.dumps(product))
        cv2.imwrite(str(product_dir / "MSU-MR-2.png"), np.full((480, 512), 90, np.uint8))
        p = load_pass(folder, channels=(2,))
        rows.append({"name": p.name, "norad": p.norad, "selected_group": "dev", "files": input_files(archive, p)})
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"schema_version": 1, "passes": [rows[1], {"selected_group": "heldout"}, rows[0]]}))
    report = run(archive, manifest, [], "embedded", True)
    sat = report["satellites"]["57166"]
    assert sat["seed_pass"] == decoded_pass.name
    assert sat["synthetic_first_pass_fit"][RATE] == pytest.approx(INJECTION, rel=0.005)
    later = sat["passes"][1]["synthetic"]
    assert later["role"] == "future" and later["common_scored"] > 0
    assert later["rate_only_rms_px"] < min(later["fixed_rms_px"], later["clock_only_rms_px"])
    alt = later["same_pass_clock_alternative"]
    assert set(alt["train_grid_indices"]).isdisjoint(alt["check_grid_indices"])
    # The loader accepts an OMM with an empty OBJECT_ID. Differential corrections
    # should still use the same physical elements and never require that designator.
    explicit = tmp_path / "seeds.json"
    explicit.write_text(json.dumps(sat["seed"]["interpreted_omm_fields"]))
    other = run(archive, manifest, [], str(explicit), False)["satellites"]["57166"]
    assert other["synthetic_first_pass_fit"][RATE] == pytest.approx(sat["synthetic_first_pass_fit"][RATE], abs=1e-9)
    assert not report["operational_update"]
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    (decoded_pass / "metadata.json").write_text("{}")
    with pytest.raises(ValueError, match="changed"):
        run(archive, manifest, [], "embedded", True)


def test_paired_pixels_keep_reader_order_and_reviewed_gate_reserves_future(decoded_pass):
    from src.orbit_trial import paired_landmarks, reviewed_evidence

    p = load_pass(decoded_pass, channels=(2,))
    inputs = input_files(decoded_pass.parent, p)
    img = p.product_dir / p.channel_metadata[2]["file"]
    sha = inputs[str(img.relative_to(decoded_pass.parent))]["sha256"]
    row = int(np.flatnonzero(p.usable_lines((2,)))[0])
    primary = {
        "status": "picked",
        "pixel": [4, row],
        "picking_radius_px": 2,
        "reason": "tip visible",
        "definition": "western tip",
        "vertex": 0,
    }
    second = primary | {"pixel": [6, row]}
    readers = [({}, {p.name: {"image_sha256": sha, "points": [q]}}) for q in (primary, second)]
    result = paired_landmarks(p, readers, np.array([[15, 50]]), inputs, decoded_pass.parent)
    assert result == [{"vertex": 0, "primary_pixel": [4, row], "comparison_pixel": [6, row]}]
    rejected = primary | {"status": "rejected", "pixel": None}
    readers[1][1][p.name]["points"] = [rejected]
    assert paired_landmarks(p, readers, np.array([[15, 50]]), inputs, decoded_pass.parent) == []

    def pass_result(name, dof, signal):
        return {
            "pass_name": name,
            "reviewed": {
                "supported": 2,
                "reader_distance_median_px": 3,
                "conditioning": {"remaining_coordinate_dof": dof, "remaining_signal_rms_px": signal},
            },
        }

    first, later = pass_result("first", 0, 0), pass_result("later", 4, 20)
    evidence = reviewed_evidence([first, later])
    assert evidence["training_passes"] == ["first"]
    assert evidence["later_comparison_pass"] == "later"
    assert evidence["evidence_limits"] == ["per_pass_nuisance_spans_training_coordinates"]
    assert "no_later_reviewed_comparison" in reviewed_evidence([later])["evidence_limits"]
