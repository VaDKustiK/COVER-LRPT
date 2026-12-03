import argparse
import sys
from importlib import import_module

COMMANDS = {
    "start": ("start_station", "Start or resume automatic pass processing from .env"),
    "station": ("station", "Initialize, run and inspect the offline station"),
    "fetch-omms": ("fetch_omms", "Download a starting OMM pair (requires internet)"),
    "next-pass": ("pass_predictor", "Predict a satellite's next contact from local elements"),
    "map": ("map_predictor", "Project the offline coastline into a decoded pass"),
    "match": ("coast_match", "Measure coastal landmarks in a channel-2 image"),
    "audit": ("dataset_audit", "Inventory and verify decoded research inputs"),
    "measurement-study": ("measurement_study", "Evaluate timing, pointing and orbital sensitivity"),
    "orbit-trial": ("orbit_trial", "Run the restricted mean-motion experiment"),
    "replay": ("offline_replay", "Issue or score historical pass forecasts"),
    "simulate": ("simulate_pass", "Render artificial passes or score published orbits"),
    "demo": ("demo_refinement", "Run the offline two-satellite refinement demonstration"),
}


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(
        prog="cover-lrpt",
        description="Process METEOR LRPT passes automatically or run an individual operation.",
        epilog="Use 'cover-lrpt start --once' for one cycle or 'cover-lrpt COMMAND --help' for command options.",
    )
    commands = parser.add_subparsers(dest="command", metavar="COMMAND", required=True)
    for name, (_, description) in COMMANDS.items():
        commands.add_parser(name, help=description)
    if not args:
        parser.print_help()
        return 0
    name = parser.parse_args(args[:1]).command
    module, _ = COMMANDS[name]
    handler = import_module(f".{module}", __package__)
    return handler.main(args[1:], prog=f"{parser.prog} {name}")
