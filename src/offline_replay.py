import argparse
import json
import os
from collections import Counter
from dataclasses import asdict
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np
from dotenv import find_dotenv, load_dotenv
from skyfield.api import EarthSatellite, wgs84

from .coast_match import CATALOG, SETTINGS, measure_landmarks
from .dataset_audit import fingerprint, implementation_record, input_files, json_bytes
from .geometry import MapPredictor, Scanner, observation_times, timescale
from .geometry_orbit import validate_fields
from .orbit_trial import rms, supported_run
from .pass_loader import load_pass
from .timing import PASS_DIR_RE, WINDOW_AFTER_S, aos_from_folder

HORIZONS = (24, 48, 72)
HALF_WINDOW_H = 6
ASSOCIATION_S = 1800
HOUR = 3600


def utc(seconds):
    return datetime.fromtimestamp(seconds, UTC).isoformat()


def read(path):
    return json.loads(path.read_bytes())


def contacts(sat, station, start, end):
    """List complete geometric horizon crossings whose highest culmination is in [start,end)."""
    ts = timescale()
    times, codes = sat.find_events(
        station,
        *[ts.from_datetime(datetime.fromtimestamp(t, UTC)) for t in (start - HOUR, end + HOUR)],
        altitude_degrees=0,
    )
    rise = peak = None
    events = []
    for time, code in zip(times, codes, strict=True):
        stamp = time.utc_datetime().timestamp()
        if code == 0:
            rise, peak = stamp, None
        elif code == 1 and rise is not None:
            elevation = float((sat - station).at(time).altaz()[0].degrees)
            if peak is None or elevation > peak[1]:
                peak = (stamp, elevation)
        elif code == 2:
            if rise is not None and peak is not None and start <= peak[0] < end:
                events.append({"rise": rise, "peak": peak[0], "set": stamp, "peak_elevation_deg": peak[1]})
            rise = peak = None
    return events


def replay_satellite(seed_record, norad):
    if seed_record.get("source") != "explicit_local_omm":
        raise ValueError("rebuild the trial and forecasts with an explicit local OMM before propagating this seed")
    fields = seed_record["interpreted_omm_fields"]
    validate_fields(fields, norad)
    return EarthSatellite.from_omm(timescale(), fields)


def issue(trial_path, first_origin, origins, cadence_hours, location):
    trial = read(trial_path)
    if trial.get("operational_update") is not False or not trial["satellites"]:
        raise ValueError("expected a restricted trial retaining the seed orbits")
    if origins < 1 or cadence_hours < 1 or first_origin.utcoffset() is None:
        raise ValueError("use a timezone-aware origin and positive issue count and cadence")
    lat, lon, height = location
    if not np.isfinite(location).all() or abs(lat) > 90 or abs(lon) > 180:
        raise ValueError("invalid station coordinates")
    start = first_origin.timestamp()
    station = wgs84.latlon(lat, lon, height)
    states = {}
    forecasts = []
    for key, group in sorted(trial["satellites"].items()):
        sat = replay_satellite(group["seed"], int(key))
        epoch = sat.epoch.utc_datetime().timestamp()
        passes = group["passes"]
        names = [p["pass_name"] for p in passes]
        anchors = [aos_from_folder(name) for name in names]
        if (
            not names
            or names[0] != group["seed_pass"]
            or anchors != sorted(set(anchors))
            or any(int(n.split("_")[-1]) != int(key) for n in names)
            or epoch > anchors[0]
            or max(anchors) + WINDOW_AFTER_S >= start
        ):
            raise ValueError("seed and all contributing development windows must precede first issue")
        fits = [
            (p["pass_name"], p["reviewed"]["clock_trained_s"]) for p in passes if "clock_trained_s" in p["reviewed"]
        ]
        if len(fits) > 1 or (fits and not np.isfinite(fits[0][1])):
            raise ValueError("expected at most one finite transferred clock per satellite")
        last = max((aos_from_folder(p["pass_name"]) for p in passes if p["reviewed"]["supported"]), default=None)
        states[key] = {
            "seed": group["seed"],
            "seed_pass": names[0],
            "element_epoch": epoch,
            "development_passes": names,
            "last_reviewed_pass_anchor": last,
            "clock_training_pass": fits[0][0] if fits else None,
            "clock_s": fits[0][1] if fits else None,
        }
        for index in range(origins):
            origin = start + index * cadence_hours * HOUR
            for horizon in HORIZONS:
                lo, hi = (origin + (horizon + d) * HOUR for d in (-HALF_WINDOW_H, HALF_WINDOW_H))
                rows = contacts(sat, station, lo, hi)
                for event in rows:
                    event.update(
                        lead_hours=(event["peak"] - origin) / HOUR, element_age_days=(event["peak"] - epoch) / 86400
                    )
                forecasts.append(
                    {
                        "norad": key,
                        "issued_at": origin,
                        "issued_utc": utc(origin),
                        "horizon_hours": horizon,
                        "start": lo,
                        "end": hi,
                        "decision": "retain_seed",
                        "hours_since_last_reviewed_anchor": (origin - last) / HOUR if last is not None else None,
                        "contacts": rows,
                    }
                )
    return {
        "schema_version": 1,
        "availability": "conditional: entire prior trial supplied by first issue; historical delivery unknown",
        "policy": "retain_seed",
        "half_window_hours": HALF_WINDOW_H,
        "cadence_hours": cadence_hours,
        "minimum_elevation_deg": 0,
        "station_lat_lon_height_m": list(location),
        "training_trial": fingerprint(trial_path),
        "implementation": implementation_record(),
        "sgp4_version": version("sgp4"),
        "states": states,
        "forecasts": forecasts,
    }


def associate(events, names):
    """Only unique one-to-one temporal associations survive, including in ambiguous clusters."""
    candidates = [[n for n in names if abs(aos_from_folder(n) - e["peak"]) <= ASSOCIATION_S] for e in events]
    count = Counter(n for group in candidates for n in group)
    result = []
    for group in candidates:
        if not group:
            result.append(("no_archive_record", None))
        elif len(group) == 1 and count[group[0]] == 1:
            result.append(("associated", group[0]))
        else:
            result.append(("ambiguous", None))
    return result


def timing_score(tags, event, offset):
    if offset is None or not len(tags):
        return None
    adjusted = tags + offset
    return {
        "groups": len(tags),
        "inside": int(((adjusted >= event["rise"]) & (adjusted <= event["set"])).sum()),
        "first_after_rise_s": float(adjusted.min() - event["rise"]),
        "last_before_set_s": float(event["set"] - adjusted.max()),
    }


def image_score(p, model, offset, catalog):
    points, meta, coordinates = measure_landmarks(p, model, catalog)
    indices = [i for i, point in enumerate(points) if point["accepted"]]
    fixed_only = []
    paired = []
    if indices:
        ll = coordinates[indices]
        observed = np.array([points[i]["measured_pixel"] for i in indices])
        base = np.array([points[i]["predicted_pixel"] for i in indices])
        usable = p.usable_lines((2,))
        runs = supported_run(base, usable)
        eligible = (runs > 0) & (runs == supported_run(observed, usable))
        fixed_only = (observed[eligible] - base[eligible]).tolist()
        if offset is not None:
            shifted = MapPredictor(model.satellite, model.times + offset, model.scanner)
            other = shifted.geo_to_pixel(ll[:, 1], ll[:, 0])
            for i in np.flatnonzero(eligible & (runs == supported_run(other, usable))):
                paired.append(
                    {
                        "vertex": points[indices[i]]["vertex"],
                        "fixed_xy": (observed[i] - base[i]).tolist(),
                        "clock_xy": (observed[i] - other[i]).tolist(),
                    }
                )
    fixed = rms(np.asarray([r["fixed_xy"] for r in paired]))
    clock = rms(np.asarray([r["clock_xy"] for r in paired]))
    return {
        "status": "evaluated",
        "map": meta["asset"],
        "attempts": points,
        "accepted": len(indices),
        "fixed_supported": len(fixed_only),
        "fixed_all_supported_rms_px": rms(np.asarray(fixed_only)),
        "common": len(paired),
        "residuals_px": paired,
        "fixed_rms_px": fixed,
        "retain_rms_px": fixed,
        "clock_rms_px": clock,
        "paired_clock_minus_fixed_rms_px": clock - fixed if clock is not None and fixed is not None else None,
    }


def observation(folder, state, include_image, catalog):
    try:
        p = load_pass(folder, strict_identity=False)
        files = input_files(folder.parent, p)
        status = p.identity.status if p.identity else "incomplete"
        if status == "consistent":
            status = p.status
        tags = np.empty(0)
        if status == "ok":
            tags = observation_times(p, "fitted")[:: p.lines_per_frame]
            tags = tags[np.isfinite(tags)]
    except (OSError, ValueError, KeyError, EOFError, TypeError) as exc:
        return {
            "status": "unreadable_product",
            "detail": str(exc),
            "image": {"status": "unreadable_product"} if include_image else None,
        }, np.empty(0)
    record = {"status": status, "files": files, "image": {"status": status} if include_image else None}
    if include_image and status == "ok":
        try:
            p = load_pass(folder, channels=(2,))
            record["files"] = input_files(folder.parent, p)
            if 2 not in p.images:
                record["image"] = {"status": "missing_channel_2"}
                return record, tags
            scanner = Scanner.from_pass(p)
        except (OSError, ValueError, KeyError, EOFError, TypeError) as exc:
            record["image"] = {"status": "unusable_image", "detail": str(exc)}
            return record, tags
        sat = replay_satellite(state["seed"], p.norad)
        model = MapPredictor(sat, observation_times(p, "fitted"), scanner)
        record["image"] = image_score(p, model, state["clock_s"], catalog)
    return record, tags


def score(archive, forecast_path, image_list, catalog):
    report = read(forecast_path)
    if report["schema_version"] != 1 or report["policy"] != "retain_seed":
        raise ValueError("expected frozen retain-seed forecasts")
    requested = read(image_list) if image_list else []
    if not isinstance(requested, list) or any(
        not isinstance(n, str) or not PASS_DIR_RE.fullmatch(n) for n in requested
    ):
        raise ValueError("image list must contain pass folder names")
    if len(set(requested)) != len(requested):
        raise ValueError("duplicate image pass")
    if not archive.is_dir():
        raise ValueError("missing archive directory")
    anchors = {
        f.name: aos_from_folder(f.name) for f in archive.iterdir() if f.is_dir() and PASS_DIR_RE.fullmatch(f.name)
    }
    data = {}
    timestamps = {}
    windows = []
    for window in report["forecasts"]:
        key = window["norad"]
        state = report["states"][key]
        names = sorted(n for n, t in anchors.items() if n.endswith("_" + key) and window["start"] <= t < window["end"])
        for name in names:
            if name not in data:
                data[name], timestamps[name] = observation(archive / name, state, name in requested, catalog)
        associations = associate(window["contacts"], names)
        used = set()
        results = []
        for event, (status, name) in zip(window["contacts"], associations, strict=True):
            row = {
                "peak": event["peak"],
                "association": status,
                "recording": name,
                "fixed": None,
                "clock": None,
                "retain": None,
            }
            if name is not None:
                used.add(name)
                tags = timestamps[name]
                fixed = timing_score(tags, event, 0.0)
                row.update(fixed=fixed, retain=fixed, clock=timing_score(tags, event, state["clock_s"]))
            results.append(row)
        windows.append(
            {
                "norad": key,
                "issued_at": window["issued_at"],
                "horizon_hours": window["horizon_hours"],
                "archive_count": len(names),
                "unassociated_recordings": sorted(set(names) - used),
                "results": results,
            }
        )
    return {
        "schema_version": 1,
        "forecast": fingerprint(forecast_path),
        "implementation": implementation_record(),
        "association_tolerance_s": ASSOCIATION_S,
        "image_list": fingerprint(image_list) if image_list else None,
        "cv_settings": asdict(SETTINGS),
        "catalog": fingerprint(catalog) if requested else None,
        "image_requests_without_opportunity": sorted(set(requested) - data.keys()),
        "observations": data,
        "windows": windows,
        "summary": summarize(windows, data),
        "independent_future_landmark_score": None,
    }


def summarize(windows, data):
    summary = []
    for key, horizon in sorted({(w["norad"], w["horizon_hours"]) for w in windows}):
        subset = [w for w in windows if (w["norad"], w["horizon_hours"]) == (key, horizon)]
        rows = [r for w in subset for r in w["results"]]
        timed = [r for r in rows if r["fixed"]]
        images = [data[r["recording"]]["image"] for r in rows if r["recording"] and data[r["recording"]]["image"]]
        scored = [i for i in images if i.get("common")]
        summary.append(
            {
                "norad": key,
                "horizon_hours": horizon,
                "issued_windows": len(subset),
                "predicted_contacts": len(rows),
                "archive_count": sum(w["archive_count"] for w in subset),
                "associations": dict(Counter(r["association"] for r in rows)),
                "timed_contacts": len(timed),
                "fixed_group_coverage": coverage(timed, "fixed"),
                "clock_group_coverage": coverage(timed, "clock"),
                "image_passes_with_pairs": len(scored),
                "median_pass_fixed_rms_px": float(np.median([i["fixed_rms_px"] for i in scored])) if scored else None,
                "median_pass_clock_rms_px": float(np.median([i["clock_rms_px"] for i in scored])) if scored else None,
            }
        )
    return summary


def coverage(rows, method):
    counts = [row[method] for row in rows if row[method]]
    return (sum(c["inside"] for c in counts) / sum(c["groups"] for c in counts)) if counts else None


def main(argv=None, *, prog=None):
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    forecast = commands.add_parser("forecast", help="freeze predictions from an earlier restricted-trial report")
    forecast.add_argument("--trial", type=Path, required=True)
    forecast.add_argument(
        "--first-origin", type=datetime.fromisoformat, required=True, help="ISO timestamp with UTC offset"
    )
    forecast.add_argument("--origins", type=int, default=1)
    forecast.add_argument("--cadence-hours", type=int, default=48)
    evaluate = commands.add_parser("score", help="evaluate a saved forecast against later recorded products")
    evaluate.add_argument("--archive", type=Path, required=True)
    evaluate.add_argument("--forecast", type=Path, required=True)
    evaluate.add_argument(
        "--image-passes", type=Path, help="optional JSON array of archive folder names for CV diagnostics"
    )
    evaluate.add_argument("--catalog", type=Path, default=CATALOG)
    for command in (forecast, evaluate):
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        output = args.output.expanduser().resolve()
        if output.exists() or (args.action == "score" and output.is_relative_to(args.archive.expanduser().resolve())):
            raise ValueError("choose a new output file outside the archive")
        if args.action == "forecast":
            load_dotenv(find_dotenv(usecwd=True) if prog else None)
            location = tuple(float(os.environ[k]) for k in ("STATION_LAT", "STATION_LON", "STATION_ALT"))
            result = issue(args.trial, args.first_origin, args.origins, args.cadence_hours, location)
        else:
            result = score(args.archive.expanduser().resolve(), args.forecast, args.image_passes, args.catalog)
        payload = json_bytes(result)
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("xb") as stream:
            stream.write(payload)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"Replay failed: {exc}\n")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
