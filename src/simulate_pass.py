import argparse
import json
import shutil
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import cbor2
import cv2
import numpy as np
from skyfield.api import EarthSatellite

from .dataset_audit import fingerprint, json_bytes, within
from .geometry import MapPredictor, Scanner, observation_times, timescale
from .geometry_orbit import select_orbit
from .map_predictor import perturbed_model
from .orbit_trial import RATE
from .pass_loader import SATDUMP_SUBDIR, load_pass, read_product
from .reference_map import load_coastline
from .timing import aos_from_folder


def shoreline_crossings(lines):
    """Index geographic scanline crossings at 0.01-degree latitude for a parity land/water texture."""
    start, end = (np.concatenate([line[section] for line in lines]) for section in (slice(None, -1), slice(1, None)))
    low = np.ceil(np.minimum(start[:, 1], end[:, 1]) * 100).astype(int)
    high = np.ceil(np.maximum(start[:, 1], end[:, 1]) * 100).astype(int)
    counts = high - low
    edge = np.repeat(np.arange(len(start)), counts)
    bins = low[edge] + np.arange(len(edge)) - np.repeat(np.cumsum(counts) - counts, counts)
    fraction = (bins / 100 - start[edge, 1]) / (end[edge, 1] - start[edge, 1])
    longitude = start[edge, 0] + fraction * (end[edge, 0] - start[edge, 0])
    keys = np.sort((bins + 9000) * 361.0 + longitude + 180)
    return keys, np.searchsorted(keys, np.arange(18001) * 361.0)


def render(model, atlas):
    """Sample geographic radiance in sensor coordinates independently of the CV catalog and inverse projector."""
    keys, starts = atlas
    height, width = model.height, model.scanner.width
    image = np.zeros((height, width), np.uint8)
    for top in range(0, height, 64):
        rows = min(64, height - top)
        x, y = np.meshgrid(np.arange(0, width, 2) + 0.5, np.arange(top, top + rows, 2) + 0.5)
        lat, lon = model.pixel_to_geo(x, y)
        valid = np.isfinite(lat) & np.isfinite(lon)
        bins = np.rint(np.where(valid, lat, 0) * 100).astype(int) + 9000
        position = bins * 361.0 + np.where(valid, lon, 0) + 180
        side = (np.searchsorted(keys, position) - starts[bins]) % 2
        samples = np.where(valid, 65 + 125 * side + 6 * np.sin(y / 25 + x / 120), 0).astype(np.uint8)
        image[top : top + rows] = cv2.resize(samples, (width, rows), interpolation=cv2.INTER_LINEAR)
    image[~np.isfinite(model.times)] = 0
    return image


def generate(folders, orbit, output, rate, clock, roll):
    folders = [f.expanduser().resolve() for f in folders]
    output = output.expanduser().resolve()
    if not np.isfinite([rate, clock, roll]).all() or len({f.name for f in folders}) != len(folders):
        raise ValueError("expected finite injections and distinct pass folders")
    if output.exists() or any(output.is_relative_to(f.parent) for f in folders):
        raise ValueError("choose a new simulation directory outside the source archive")
    lines, meta = load_coastline()
    atlas = shoreline_crossings(lines)
    output.mkdir(parents=True)
    truth = {
        "seed_file": fingerprint(orbit),
        "map": meta["asset"],
        "injected_rev_day": rate,
        "clock_s": clock,
        "roll_deg": roll,
        "products": {},
    }
    for folder in folders:
        p = load_pass(folder)
        if not p.identity or p.identity.status != "consistent" or p.status != "ok" or 2 not in p.channels_available:
            raise ValueError(f"need consistent identity, supported timing and a channel-2 descriptor in {p.name}")
        sat, source = select_orbit(p, str(orbit))
        scanner = Scanner.from_pass(p)
        model = MapPredictor(
            sat, observation_times(p, "fitted") + clock, replace(scanner, roll_deg=scanner.roll_deg + roll)
        )
        model = perturbed_model(model, RATE, rate)
        dest = output / "products" / p.name
        product_dir = dest / SATDUMP_SUBDIR
        product_dir.mkdir(parents=True)
        for rel in ("metadata.json", "satdump_output/dataset.json", "satdump_output/telemetry.json"):
            if (folder / rel).is_file():
                shutil.copyfile(folder / rel, dest / rel)
        descriptor = p.channel_metadata[2]
        product = read_product(p.product_dir / "product.cbor")
        product["projection_cfg"].pop("tle", None)
        product["images"] = [descriptor]
        (product_dir / "product.cbor").write_bytes(cbor2.dumps(product))
        png = within(product_dir, descriptor["file"])
        png.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(png), render(model, atlas)):
            raise OSError(f"could not write {png}")
        truth["products"][p.name] = {
            "norad": p.norad,
            "true_mean_motion": float(source["interpreted_omm_fields"]["MEAN_MOTION"]) + rate,
            "source_product": fingerprint(p.product_dir / "product.cbor"),
            "png": fingerprint(png),
        }
    (output / "truth.json").write_bytes(json_bytes(truth))


def check(simulation, seed_file, published_file):
    truth_path = simulation / "truth.json"
    truth = json.loads(truth_path.read_bytes())
    if truth["seed_file"] != fingerprint(seed_file):
        raise ValueError("seed file differs from the simulation")
    report = {
        "simulation_truth": fingerprint(truth_path),
        "published_file": fingerprint(published_file),
        "satellites": {},
    }
    ts = timescale()
    for norad in sorted({p["norad"] for p in truth["products"].values()}):
        name = max((n for n, p in truth["products"].items() if p["norad"] == norad), key=aos_from_folder)
        p = load_pass(within(simulation / "products", name))
        seed, source = select_orbit(p, str(seed_file))
        updated, updated_source = select_orbit(p, str(published_file))
        true_rate = truth["products"][name]["true_mean_motion"]
        truth_sat = EarthSatellite.from_omm(ts, source["interpreted_omm_fields"] | {"MEAN_MOTION": true_rate})
        last = float(np.nanmax(observation_times(p, "fitted")))
        positions = []
        for horizon in (24, 48, 72):
            date = datetime.fromtimestamp(last + horizon * 3600, UTC)
            states = [s.at(ts.from_datetime(date)) for s in (truth_sat, seed, updated)]
            if any(state.message or not np.isfinite(state.position.km).all() for state in states):
                raise ValueError("unable to score SGP4 state at future evaluation time")
            true, base, new = (state.position.km for state in states)
            positions.append(
                {
                    "hours_after_last_scan": horizon,
                    "utc": date.isoformat(),
                    "seed_position_error_km": float(np.linalg.norm(true - base)),
                    "published_position_error_km": float(np.linalg.norm(true - new)),
                }
            )
        report["satellites"][str(norad)] = {
            "injected_rev_day": truth["injected_rev_day"],
            "published_delta_rev_day": float(updated_source["interpreted_omm_fields"]["MEAN_MOTION"])
            - float(source["interpreted_omm_fields"]["MEAN_MOTION"]),
            "future_positions": positions,
        }
    return report


def main(argv=None, *, prog=None):
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    render_command = commands.add_parser("render", help="create artificial decoded products and evaluator truth")
    render_command.add_argument("folders", nargs="+", type=Path, help="decoded pass templates, one or both satellites")
    render_command.add_argument("--rate", type=float, default=0, help="mean-motion injection in rev/day")
    render_command.add_argument("--clock", type=float, default=0, help="clock offset injection in seconds")
    render_command.add_argument("--roll", type=float, default=0, help="roll offset injection in degrees")
    score_command = commands.add_parser("check", help="score the final exported orbit against simulator truth")
    score_command.add_argument("--simulation", type=Path, required=True)
    score_command.add_argument("--published", type=Path, required=True)
    for command in (render_command, score_command):
        command.add_argument("--orbit", type=Path, required=True, help="local seed OMM JSON")
        command.add_argument("--output", type=Path, required=True, help="new simulation directory or new score file")
    args = parser.parse_args(argv)
    try:
        if args.command == "render":
            generate(args.folders, args.orbit, args.output, args.rate, args.clock, args.roll)
        else:
            payload = json_bytes(check(args.simulation, args.orbit, args.published))
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("xb") as stream:
                stream.write(payload)
    except (ValueError, KeyError, OSError, TypeError) as exc:
        parser.exit(1, f"Simulation failed: {exc}\n")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
