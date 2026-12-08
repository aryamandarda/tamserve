"""The `tamserve` command."""
import argparse

from tamserve import server, worker


def main(argv=None):
    ap = argparse.ArgumentParser(prog="tamserve")
    sub = ap.add_subparsers(dest="command", required=True)
    for part in (server, worker):
        part.arguments(sub)
    args = ap.parse_args(argv)
    args.run(args)
