"""Run or resume the two registered Paddy Doctor study arms sequentially."""

import argparse
from pathlib import Path
import signal

from run_rice_field_study import run_study, workflow
from leafcheck.evaluate_paddy_field_study import PLAN


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    signal.signal(signal.SIGINT, workflow.stop)
    signal.signal(signal.SIGTERM, workflow.stop)
    run_study(args.run.resolve(), PLAN, "leafcheck.evaluate_paddy_field_study")
