"""Run paired analyses against local, integrity-checked measurements."""

import argparse
import json
from .replay import EXPERIMENTS, verify

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("panel", choices=[*EXPERIMENTS, "verify", "all"])
args = parser.parse_args()
verify()
if args.panel == "verify":
    print("All reference checksums match.")
else:
    names = list(EXPERIMENTS) if args.panel == "all" else [args.panel]
    print(
        json.dumps(
            {name: EXPERIMENTS[name]() for name in names}, indent=2, allow_nan=False
        )
    )
