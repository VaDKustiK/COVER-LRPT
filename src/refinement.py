import json
from datetime import datetime

import numpy as np

from .geometry import MapPredictor, Scanner, observation_times
from .map_predictor import perturbed_model
from .measurement_study import NUISANCE, PARAMETERS, design_at
from .orbit_trial import DIFFERENCE, RATE, rms, scalar_correction, supported_run
from .pass_loader import load_pass

VERSION = 1
MIN_POINTS = 3
TRAIN_PASSES = 4
READER_MARGINS = {57166: 4.25, 59051: 7.05}


def calibration_settings(entries):
    """Only an explicitly scoped external calibration can replace independent pass nuisances."""
    result = {}
    if not isinstance(entries, dict):
        raise ValueError("expected a calibration object keyed by satellite NORAD ID")
    for key, values in entries.items():
        n = int(key)
        start, end = (datetime.fromisoformat(str(values[k])) for k in ("from_utc", "until_utc"))
        bound, margin = (float(values[k]) for k in ("max_camera_shift_px", "measurement_margin_px"))
        if (
            n not in READER_MARGINS
            or start.utcoffset() is None
            or end.utcoffset() is None
            or start >= end
            or not np.isfinite([bound, margin]).all()
            or bound < 0
            or margin <= 0
            or not isinstance(values["source"], str)
            or not values["source"].strip()
        ):
            raise ValueError("invalid image calibration scope, bound, margin or source")
        result[n] = {
            "source": values["source"],
            "from": start.timestamp(),
            "until": end.timestamp(),
            "max_camera_shift_px": bound,
            "measurement_margin_px": margin,
        }
    return result


def observations(model, usable, points, coords):
    """Store the actual correspondences and local Jacobians used by future fits."""
    selected = [i for i, p in enumerate(points) if p["accepted"]]
    rows = []
    if selected:
        ll = coords[selected]
        base = np.array([points[i]["predicted_pixel"] for i in selected])
        observed = np.array([points[i]["measured_pixel"] for i in selected])
        runs = supported_run(base, usable)
        design, valid = design_at(model, ll, base, usable, 1)
        valid &= (runs > 0) & (runs == supported_run(observed, usable))
        plus, minus = (
            perturbed_model(model, RATE, h).geo_to_pixel(ll[:, 1], ll[:, 0]) for h in (DIFFERENCE, -DIFFERENCE)
        )
        valid &= (runs == supported_run(plus, usable)) & (runs == supported_run(minus, usable))
        slopes = (plus - minus) / (2 * DIFFERENCE)
        for j in np.flatnonzero(valid):
            rows.append(
                {
                    "vertex": points[selected[j]]["vertex"],
                    "lonlat": ll[j].tolist(),
                    "base": base[j].tolist(),
                    "pixel": observed[j].tolist(),
                    "rate": slopes[j].tolist(),
                    "nuisance": design[j][:, [PARAMETERS.index(k) for k in NUISANCE]].tolist(),
                }
            )
    return {
        "version": VERSION,
        "start": float(np.nanmin(model.times)),
        "end": float(np.nanmax(model.times)),
        "rows": rows,
    }


def policy(n, obs, calibration):
    if calibration and calibration["from"] <= obs["start"] and obs["end"] <= calibration["until"]:
        return {"mode": "bounded_camera", **calibration}
    return {"mode": "free_per_pass", "measurement_margin_px": READER_MARGINS[n]}


def arrays(obs):
    rows = obs["rows"]
    b = np.array([r["rate"] for r in rows]).ravel()
    y = (np.array([r["pixel"] for r in rows]) - np.array([r["base"] for r in rows])).ravel()
    a = np.array([r["nuisance"] for r in rows]).reshape(len(y), len(NUISANCE))
    return b, y, a


def residualize(a, y):
    return y - a @ np.linalg.lstsq(a, y, rcond=None)[0]


def nuisance_floor(y, a, rules):
    if rules["mode"] == "free_per_pass":
        return rms(residualize(a, y).reshape(-1, 2))
    distances = np.linalg.norm(y.reshape(-1, 2), axis=1)
    return float(np.sqrt(np.mean(np.maximum(0, distances - rules["max_camera_shift_px"]) ** 2)))


def fit(arc, rules, search_radius):
    """Equal weight per pass, with independent nuisance parameters when uncalibrated."""
    result = {"training_passes": [name for name, _ in arc], "candidate": None}
    if len(arc) < 2:
        return result | {"reason": "need_two_training_passes"}
    rate_cols = []
    residuals = []
    clocks = []
    raw = []
    per_pass = []
    for name, obs in arc:
        b, y, a = arrays(obs)
        raw.append((b, y, a))
        if rules["mode"] == "free_per_pass":
            bb, yy = residualize(a, np.column_stack((b, y))).T
        else:
            bb, yy = b, y
        weight = 1 / np.sqrt(len(y))
        rate_cols.append(bb * weight)
        residuals.append(yy * weight)
        clocks.append(a[:, 0] * weight)
        per_pass.append(
            {
                "pass": name,
                "points": len(b) // 2,
                "nuisance_rank": int(np.linalg.matrix_rank(a)),
                "rate_rev_day": scalar_correction(bb, yy),
                "distinguishable_px_per_rev_day": rms(bb.reshape(-1, 2)),
            }
        )
    rate = scalar_correction(np.concatenate(rate_cols), np.concatenate(residuals))
    result.update(per_pass=per_pass, trial_rate_rev_day=rate)
    if rate is None or not np.isfinite(rate):
        return result | {"reason": "unobservable_rate"}
    margin = rules["measurement_margin_px"]
    for (b, y, a), info in zip(raw, per_pass, strict=True):
        predicted = (b * rate).reshape(-1, 2)
        info["rate_only_rms_px"] = rms((y - b * rate).reshape(-1, 2))
        info["nuisance_only_rms_floor_px"] = nuisance_floor(y, a, rules)
        if (
            info["rate_rev_day"] is None
            or info["rate_rev_day"] * rate <= 0
            or abs(rate) * info["distinguishable_px_per_rev_day"] <= margin
            or info["nuisance_only_rms_floor_px"] - info["rate_only_rms_px"] <= margin
        ):
            return result | {"reason": "training_cannot_distinguish_rate"}
        if abs(predicted).max() > search_radius:
            return result | {"reason": "outside_matcher_capture_range"}
    clock = scalar_correction(np.concatenate(clocks), np.concatenate([y / np.sqrt(len(y)) for _, y, _ in raw]))
    if clock is None:
        return result | {"reason": "unavailable_clock_baseline"}
    return result | {
        "reason": "await_later_pass",
        "candidate": {
            "delta_rev_day": rate,
            "transferred_clock_s": clock,
            "trained_through": max(obs["end"] for _, obs in arc),
            "training_passes": result["training_passes"],
        },
    }


def validate(folder, sat, obs, candidate, rules):
    """Use the frozen candidate at all measured sites of a later pass with nonlinear SGP4."""
    result = {"candidate": candidate, "pass": folder.name, "accepted": False}
    if obs["start"] <= candidate["trained_through"] or len(obs["rows"]) < MIN_POINTS:
        return result | {"reason": "need_separate_supported_validation"}
    p = load_pass(folder, channels=(2,))
    model = MapPredictor(sat, observation_times(p, "fitted"), Scanner.from_pass(p))
    ll = np.array([r["lonlat"] for r in obs["rows"]])
    observed = np.array([r["pixel"] for r in obs["rows"]])
    base = np.array([r["base"] for r in obs["rows"]])
    try:
        corrected, clock = (
            perturbed_model(model, k, v).geo_to_pixel(ll[:, 1], ll[:, 0])
            for k, v in ((RATE, candidate["delta_rev_day"]), ("clock_s", candidate["transferred_clock_s"]))
        )
    except (ValueError, OverflowError, FloatingPointError) as exc:
        return result | {"reason": "candidate_projection_failed", "detail": str(exc)}
    usable = p.usable_lines((2,))
    runs = supported_run(base, usable)
    if not ((runs > 0) & (runs == supported_run(corrected, usable)) & (runs == supported_run(clock, usable))).all():
        return result | {"reason": "lost_validation_support"}
    _, y, a = arrays(obs)
    fixed, alternative, score = (rms(observed - pos) for pos in (base, clock, corrected))
    null = nuisance_floor(y, a, rules)
    gain = min(fixed, alternative, null) - score
    accepted = gain > rules["measurement_margin_px"]
    return result | {
        "accepted": accepted,
        "reason": "validated_future_gain" if accepted else "insufficient_future_gain",
        "points": len(ll),
        "fixed_rms_px": fixed,
        "clock_rms_px": alternative,
        "nuisance_only_rms_floor_px": null,
        "candidate_rms_px": score,
        "minimum_gain_px": gain,
        "candidate_residuals_xy_px": (observed - corrected).tolist(),
    }


def decide(db, n, revision, folder, sat, report, calibration):
    obs = report["orbit_observations"]
    rules = policy(n, obs, calibration)
    context = {
        "version": VERSION,
        "policy": rules,
        "map": report["reference"]["sha256"],
        "catalog": report["catalog"]["sha256"],
        "settings": report["settings"],
    }
    decision = {"context": context, "validation": None, "training": None}
    if len(obs["rows"]) < MIN_POINTS:
        return decision | {"reason": "too_few_supported_matches"}
    previous = db.execute(
        """SELECT pass_name,report FROM evaluation WHERE id IN (
         SELECT max(id) FROM evaluation WHERE norad=? AND revision=? AND pass_name!=? GROUP BY pass_name)
         ORDER BY id DESC""",
        (n, revision, folder.name),
    )
    arc = []
    for name, payload in previous:
        old = json.loads(payload)
        measurement = old.get("orbit_observations")
        decision_then = old.get("refinement", {})
        if decision_then.get("context") != context or not measurement or len(measurement["rows"]) < MIN_POINTS:
            continue
        if measurement["end"] >= (arc[-1][1]["start"] if arc else obs["start"]):
            continue
        if not arc:
            pending = (decision_then.get("training") or {}).get("candidate")
            if pending:
                decision["validation"] = validate(folder, sat, obs, pending, rules)
                if decision["validation"]["accepted"]:
                    return decision | {"reason": "validated_future_gain"}
        arc.append((name, measurement))
        if len(arc) == TRAIN_PASSES - 1:
            break
    arc.reverse()
    training = fit([*arc, (folder.name, obs)], rules, report["settings"]["search_radius"])
    return decision | {"training": training, "reason": training["reason"]}


def updated_fields(seed, candidate, created_utc):
    keys = (
        "OBJECT_NAME",
        "OBJECT_ID",
        "CENTER_NAME",
        "REF_FRAME",
        "TIME_SYSTEM",
        "MEAN_ELEMENT_THEORY",
        "EPOCH",
        "NORAD_CAT_ID",
        "CLASSIFICATION_TYPE",
        "EPHEMERIS_TYPE",
        "REV_AT_EPOCH",
        "MEAN_MOTION_DOT",
        "MEAN_MOTION_DDOT",
        "BSTAR",
        "INCLINATION",
        "RA_OF_ASC_NODE",
        "ECCENTRICITY",
        "ARG_OF_PERICENTER",
        "MEAN_ANOMALY",
    )
    fields = {k: seed[k] for k in keys if k in seed}
    return fields | {
        "CCSDS_OMM_VERS": "2.0",
        "ORIGINATOR": "COVER-LRPT",
        "CREATION_DATE": created_utc,
        "MEAN_MOTION": float(seed["MEAN_MOTION"]) + candidate["delta_rev_day"],
        "ELEMENT_SET_NO": 0,
        "CENTER_NAME": "EARTH",
        "REF_FRAME": "TEME",
        "TIME_SYSTEM": "UTC",
        "MEAN_ELEMENT_THEORY": "SGP4",
    }
