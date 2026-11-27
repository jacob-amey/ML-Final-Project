"""Replay the registered Paddy Doctor training intervention on separate rice sources."""

import argparse
from pathlib import Path

from .common import ROOT
from .evaluate_rice_field_study import compare, given_rice


PLAN = ROOT / "configs/leafcheck_paddy_field_study_v1.json"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--given-rice", action="store_true", help="Replay condition ranking with the true crop supplied")
    args = parser.parse_args()
    evaluate = given_rice if args.given_rice else compare
    evaluate(args.run, args.output, PLAN)
