import argparse
import json
from pathlib import Path

import numpy as np

from .dataset_audit import fingerprint, implementation_record, input_files, json_bytes, verify_manifest, within
from .geometry import MapPredictor, Scanner, observation_times
from .geometry_orbit import select_orbit
from .map_predictor import perturbed_model
from .measurement_study import NUISANCE, PARAMETERS, checked_points, design_at, grid_targets, load_sheets
from .pass_loader import load_pass
from .reference_map import load_coastline
from .timing import aos_from_folder

RATE = "mean_motion_rev_day"
INJECTION = 0.0001
DIFFERENCE = INJECTION / 10


def rms(vectors):
    return float(np.sqrt(np.mean(np.sum(vectors**2, axis=1)))) if len(vectors) else None


def scalar_correction(column, residual):
    """Unweighted one-parameter differential correction in physical units."""
    x, y = column.ravel(), residual.ravel()
    power = x @ x
    return float((x @ y) / power) if power > 0 else None


def conditioning(rate_column, nuisance):
    """Project one physical rate step off the per-pass nuisance space."""
    if not len(rate_column):
        return None
    change = rate_column.ravel() * INJECTION
    matrix = nuisance.reshape(len(change), len(NUISANCE))
    coef, _, rank, _ = np.linalg.lstsq(matrix, change, rcond=None)
    remainder = change - matrix @ coef
    joint = np.column_stack((matrix, change))
    norms = np.linalg.norm(joint, axis=0)
    scaled = joint / np.where(norms > 0, norms, 1)
    singular = np.linalg.svd(scaled, compute_uv=False)
    joint_rank = int(np.linalg.matrix_rank(scaled))
    return {
        "nuisance_rank": int(rank),
        "remaining_coordinate_dof": int(len(change) - rank),
        "raw_signal_rms_px": rms(change.reshape(-1, 2)),
        "remaining_signal_rms_px": rms(remainder.reshape(-1, 2)),
        "equivalent_nuisance_change": dict(zip(NUISANCE, coef.tolist(), strict=True)),
        "normalized_joint_singular_values": singular.tolist(),
        "normalized_joint_rank": joint_rank,
        "normalized_joint_condition": float(singular[0] / singular[-1]) if joint_rank == joint.shape[1] else None,
    }


def supported_run(pixels, usable):
    """Zero denotes unsupported. Positive IDs distinguish finite contiguous image runs."""
    y = pixels[:, 1]
    ok = np.isfinite(pixels).all(axis=1) & (y >= 0) & (y <= len(usable) - 1)
    safe = np.where(ok, y, 0)
    lo, hi = np.floor(safe).astype(int), np.ceil(safe).astype(int)
    runs = np.cumsum(usable & ~np.r_[False, usable[:-1]])
    return np.where(ok & usable[lo] & usable[hi], runs[lo], 0)


def paired_landmarks(p, readers, vertices, inputs, archive):
    img = p.product_dir / p.channel_metadata[2]["file"]
    sha = inputs[str(img.relative_to(archive))]["sha256"]
    groups = [
        checked_points(sheets[p.name], sha, vertices, p.images[2], p.usable_lines((2,)))
        for _, sheets in readers
        if p.name in sheets
    ]
    if len(groups) != 2:
        return []
    primary, comparison = groups
    return [
        {"vertex": v, "primary_pixel": primary[v]["pixel"], "comparison_pixel": comparison[v]["pixel"]}
        for v in sorted(primary.keys() & comparison.keys())
        if primary[v].get("usable_pixel") and comparison[v].get("usable_pixel")
    ]


def analyze(model, usable, grid, pairs, vertices, synthetic_fit, earlier_clock):
    observed = np.array([q["primary_pixel"] for q in pairs]).reshape(-1, 2)
    other_reader = np.array([q["comparison_pixel"] for q in pairs]).reshape(-1, 2)
    ll = np.vstack((grid, vertices[[q["vertex"] for q in pairs]]))

    def project(m):
        return m.geo_to_pixel(ll[:, 1], ll[:, 0])

    base = project(model)
    runs = supported_run(base, usable)
    design, valid = design_at(model, ll, base, usable, 1)
    valid &= runs > 0
    slopes = []
    for h in (DIFFERENCE, DIFFERENCE / 2):
        plus, minus = (project(perturbed_model(model, RATE, sign * h)) for sign in (1, -1))
        valid &= (supported_run(plus, usable) == runs) & (supported_run(minus, usable) == runs)
        slopes.append((plus - minus) / (2 * h))
    rate, half_rate = slopes
    nuisance = design[:, :, [PARAMETERS.index(n) for n in NUISANCE]]
    clock = nuisance[:, :, 0]
    ix = np.arange(len(grid))
    inject = project(perturbed_model(model, RATE, INJECTION))
    sim = ix[valid[ix] & (supported_run(inject, usable)[ix] == runs[ix])]
    is_training = synthetic_fit is None
    if is_training:
        residual = inject[sim] - base[sim]
        synthetic_fit = {
            RATE: scalar_correction(rate[sim], residual),
            "clock_s": scalar_correction(clock[sim], residual),
        }
        if None in synthetic_fit.values():
            raise ValueError("first development pass lacks supported synthetic training information")
    corrected = project(perturbed_model(model, RATE, synthetic_fit[RATE]))
    clock_only = project(perturbed_model(model, "clock_s", synthetic_fit["clock_s"]))
    keep = (supported_run(corrected, usable) == runs) & (supported_run(clock_only, usable) == runs)
    score = sim[keep[sim]]
    synthetic = {
        "role": "train" if is_training else "future",
        "grid_targets": len(grid),
        "supported_for_injection": len(sim),
        "common_scored": len(score),
        "scored_grid_indices": score.tolist(),
        "fixed_rms_px": rms(inject[score] - base[score]),
        "clock_only_rms_px": rms(inject[score] - clock_only[score]),
        "rate_only_rms_px": rms(inject[score] - corrected[score]),
        "conditioning": conditioning(rate[sim], nuisance[sim]),
    }
    ids = np.arange(len(grid), len(ll))
    good = valid[ids]
    if len(pairs):
        good &= supported_run(observed, usable) == runs[ids]
        good &= supported_run(other_reader, usable) == runs[ids]
    ix = ids[good]
    residual = observed[good] - base[ix]
    for i, pair in enumerate(pairs):
        pair["supported"] = bool(good[i])
        if good[i]:
            pair["fixed_residual_xy_px"] = (observed[i] - base[ids[i]]).tolist()
    real = {
        "pairs": pairs,
        "supported": len(ix),
        "conditioning": conditioning(rate[ix], nuisance[ix]),
        "step_halving_difference_rms_px": rms((rate[ix] - half_rate[ix]) * INJECTION),
        "reader_distance_median_px": float(np.median(np.linalg.norm(observed[good] - other_reader[good], axis=1)))
        if len(ix)
        else None,
        "fixed_rms_px": rms(residual),
        "clock_transfer": None,
    }

    training = sim[::2]
    alt_clock = scalar_correction(clock[training], inject[training] - base[training])
    synthetic["same_pass_clock_alternative"] = None
    if alt_clock is not None:
        alternative = project(perturbed_model(model, "clock_s", alt_clock))
        supported = (supported_run(alternative, usable) == runs) & (supported_run(inject, usable) == runs)
        grid_check = sim[1::2]
        grid_check = grid_check[supported[grid_check]]
        reviewed_check = ix[supported[ix]]
        synthetic["same_pass_clock_alternative"] = {
            "clock_s": alt_clock,
            "train_grid_indices": training.tolist(),
            "check_grid_indices": grid_check.tolist(),
            "check_grid_rms_px": rms(alternative[grid_check] - inject[grid_check]),
            "check_vertices": [pairs[i - len(grid)]["vertex"] for i in reviewed_check],
            "check_vertex_rms_px": rms(alternative[reviewed_check] - inject[reviewed_check]),
        }

    if earlier_clock is not None:
        previous = project(perturbed_model(model, "clock_s", earlier_clock))
        matched = supported_run(previous, usable)[ix] == runs[ix]
        real["clock_transfer"] = {
            "earlier_clock_s": earlier_clock,
            "common_scored": int(matched.sum()),
            "fixed_rms_px": rms(residual[matched]),
            "clock_only_rms_px": rms(observed[good][matched] - previous[ix[matched]]),
        }
    elif len(ix):
        earlier_clock = scalar_correction(clock[ix], residual)
        real["clock_trained_s"] = earlier_clock
    return synthetic, synthetic_fit, real, earlier_clock


def reviewed_evidence(passes):
    """Reserve the last reviewed pass as a future comparison when one exists."""
    reviewed = [p for p in passes if p["reviewed"]["supported"]]
    training = reviewed[:-1] if len(reviewed) > 1 else reviewed
    reasons = []
    if len(reviewed) < 2:
        reasons.append("no_later_reviewed_comparison")
    if not training:
        reasons.append("no_supported_reviewed_training_landmarks")
    elif all(p["reviewed"]["conditioning"]["remaining_coordinate_dof"] == 0 for p in training):
        reasons.append("per_pass_nuisance_spans_training_coordinates")
    elif all(
        p["reviewed"]["conditioning"]["remaining_signal_rms_px"] <= p["reviewed"]["reader_distance_median_px"]
        for p in training
    ):
        reasons.append("remaining_test_signal_within_observed_reader_disagreement_on_each_training_pass")
    return {
        "training_passes": [p["pass_name"] for p in training],
        "later_comparison_pass": reviewed[-1]["pass_name"] if len(reviewed) > 1 else None,
        "evidence_limits": reasons,
        "clock_and_pointing_calibration": "unknown",
        "real_orbit_fit": None,
    }


def run(archive, manifest, paths, orbit, allow_nonstandard):
    data = json.loads(manifest.read_bytes())
    dev = sorted((r for r in data["passes"] if r["selected_group"] == "dev"), key=lambda r: aos_from_folder(r["name"]))
    names = {r["name"] for r in dev}
    if not names or len(names) != len(dev):
        raise ValueError("need distinct audited development passes")
    selected = {"schema_version": data["schema_version"], "passes": dev}
    failures = verify_manifest(archive, selected)
    if failures:
        raise ValueError(f"development inputs changed: {failures}")
    lines, meta = load_coastline()
    vertices = np.concatenate(lines)
    readers = load_sheets(paths, names, meta["asset"]["sha256"])
    if len(readers) not in (0, 2):
        raise ValueError("provide two distinct readers (primary first), or omit picks for synthetic controls")
    sats = {}
    for norad in sorted({r["norad"] for r in dev}):
        sat = source = None
        previous_end = None
        fitted = earlier_clock = None
        passes = []
        for row in (r for r in dev if r["norad"] == norad):
            p = load_pass(within(archive, row["name"]), channels=(2,))
            if (
                p.norad != norad
                or not p.identity
                or p.identity.status != "consistent"
                or p.status != "ok"
                or 2 not in p.images
            ):
                raise ValueError(f"ineligible pass {p.name}")
            inputs = input_files(archive, p)
            if any(row["files"].get(k) != v for k, v in inputs.items()):
                raise ValueError(f"unverified input for {p.name}")
            if sat is None:
                sat, source = select_orbit(p, orbit, allow_nonstandard=allow_nonstandard)
                if sat.epoch.utc_datetime().timestamp() > p.aos:
                    raise ValueError("seed epoch must precede the first development pass")
            model = MapPredictor(sat, observation_times(p, "fitted"), Scanner.from_pass(p))
            usable = p.usable_lines((2,))
            if not usable.any():
                raise ValueError(f"no usable channel-2 rows for {p.name}")
            start, end = float(model.times[usable].min()), float(model.times[usable].max())
            if previous_end is not None and start <= previous_end:
                raise ValueError(f"development pass intervals overlap or are out of order for {norad}")
            previous_end = end
            pairs = paired_landmarks(p, readers, vertices, inputs, archive)
            synthetic, fitted, real, earlier_clock = analyze(
                model, usable, grid_targets(model, usable), pairs, vertices, fitted, earlier_clock
            )
            passes.append({"pass_name": p.name, "inputs": inputs, "synthetic": synthetic, "reviewed": real})
        sats[str(norad)] = {
            "seed_pass": passes[0]["pass_name"],
            "seed": source,
            "synthetic_first_pass_fit": fitted,
            "reviewed_evidence": reviewed_evidence(passes),
            "passes": passes,
        }
    if verify_manifest(archive, selected):
        raise ValueError("development inputs changed during experiment")
    return {
        "schema_version": 1,
        "manifest": fingerprint(manifest),
        "readers": [r for r, _ in readers],
        "implementation": implementation_record(),
        "map": meta["asset"],
        "injection_rev_day": INJECTION,
        "difference_step_rev_day": DIFFERENCE,
        "nuisance_per_pass": NUISANCE,
        "satellites": sats,
        "use": "research diagnostic; synthetic estimates only",
        "operational_update": False,
    }


def main(argv=None, *, prog=None):
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument(
        "--picks", action="append", type=Path, default=[], help="two review sheets, primary reader first"
    )
    parser.add_argument(
        "--orbit", required=True, help="embedded (first pass per satellite only), or a local OMM JSON file"
    )
    parser.add_argument("--allow-nonstandard-tle", action="store_true")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    archive, output = (p.expanduser().resolve() for p in (args.archive, args.output))
    try:
        if output.exists() or output.is_relative_to(archive):
            raise ValueError("choose a new report file outside the archive")
        report = run(archive, args.manifest, args.picks, args.orbit, args.allow_nonstandard_tle)
        payload = json_bytes(report)
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("xb") as f:
            f.write(payload)
    except (ValueError, OSError, TypeError, KeyError) as exc:
        parser.exit(1, f"Orbit trial failed: {exc}\n")
    print(f"Saved restricted mean-motion trial to {output}")


if __name__ == "__main__":
    main()
