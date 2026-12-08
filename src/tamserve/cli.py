"""The `tamserve` command."""
import argparse
import os
import warnings

from tamserve import recorded, server, worker

# EdgeTAM's code warns that an optional compiled part of it is not built, on every start of every
# worker. tamserve has never built it, and nobody running a command can act on it.
_NOISE = "cannot import name '_C'"


def main(argv=None):
    ap = argparse.ArgumentParser(prog="tamserve")
    sub = ap.add_subparsers(dest="command", required=True)
    for part in (server, recorded, worker):
        part.arguments(sub)
    args = ap.parse_args(argv)
    warnings.filterwarnings("ignore", message=_NOISE)
    os.environ.setdefault("PYTHONWARNINGS", f"ignore:{_NOISE}")  # for the worker processes a command starts
    args.run(args)
