"""CLI for the alpha benchmark."""

import argparse
import json
from pathlib import Path

from .metrics import reference


def main():
    p = argparse.ArgumentParser(prog="ora-lite")
    cmd = p.add_subparsers(dest="command", required=True)
    for name, helptext in [
        ("laptop", "Recompute the archived Mac replay statistics"),
        ("report", "Recompute published statistics without a GPU"),
        ("geometry", "Time generated RGB and state through the geometry front end"),
        ("replay", "Run the pinned private fixture on CUDA"),
    ]:
        q = cmd.add_parser(name, help=helptext)
        q.add_argument("--out", type=Path)
        if name == "replay":
            q.add_argument("--runtime", type=Path, required=True)
            q.add_argument("--samples", type=Path, required=True)
    args = p.parse_args()
    if args.command == "report":
        result = reference()
    elif args.command == "laptop":
        from .laptop import report

        result = report()
    elif args.command == "geometry":
        from .synthetic import benchmark

        result = benchmark()
    else:
        from .replay import replay

        result = replay(args.runtime, args.samples)
    data = json.dumps(result, indent=2, allow_nan=False)
    if args.out:
        args.out.write_text(data + chr(10))
    print(data)


if __name__ == "__main__":
    main()
