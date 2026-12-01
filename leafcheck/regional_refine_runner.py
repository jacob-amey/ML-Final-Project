"""Run and select bounded regional refinements without opening the historical test split."""

import argparse
import fcntl
from pathlib import Path
import time

import numpy as np
import torch

from .common import atomic_json, write_csv
from .regional_refine import calibration, choose, context, evaluate_one, read, stress_indices
from .regional_refine_delivery import bundle, diagnostics, external, report
from .regional_workflow import experiment, log
from .train import device_for


def run(root, original, lock):
    torch.set_num_threads(4)
    frozen, cache = context(original)
    indices = stress_indices(cache)
    write_csv(root / "stress_membership.csv", [cache.rows[i] for i in indices])
    status = root / "runner.json"
    state = read(status) if status.exists() else {"run_states": {}, "deadline": time.time() + 100 * 60}
    deadline = state["deadline"]
    atomic_json(status, state)
    device = device_for("auto")
    candidates = {"original": original / "model.pt"}
    results = {}
    freeze = root / "final/freeze.json"
    if freeze.exists():
        decision = read(root / "decision.json")
        for spec in (root / "scores").glob("*/metrics.json"):
            results[spec.parent.name] = read(spec)
    else:
        base = read(root / "configs/control.json")
        if experiment(state, root, base, "control", lock, deadline - 300) is None:
            raise RuntimeError("Control did not finish. Its latest checkpoint has been preserved.")
        candidates["control"] = root / "experiments/control/best_model.pt"
        baseline = evaluate_one(root, original, cache, frozen, indices, "original", candidates["original"], device)
        results["original"] = baseline
        saved = read(original / "validation_metrics.json")
        if abs(saved["macro_f1"] - baseline["clean"]["macro_f1"]) > 1e-10:
            raise ValueError("Baseline inference does not reproduce its saved validation result")
        log(f"Repeated original validation F1 {baseline['clean']['macro_f1']:.6f}; stress F1 {baseline['stress_mean_macro_f1']:.6f}")
        breakdown = baseline["clean"]
        cross_fraction = breakdown["wrong_crop"] / (breakdown["wrong_crop"] + breakdown["same_crop_wrong_condition"])
        trials = [
            ("crop_auxiliary", {**base, "experiment": "crop_auxiliary", "crop_loss_weight": .20,
              "hypothesis": f"{cross_fraction:.1%} of clean validation mistakes were wrong-crop. Add marginal supervision with the same 125-way head."}),
        ]
        stress_drop = baseline["matching_clean_stress_subset"]["macro_f1"] - baseline["detail"]["macro_f1"]
        if stress_drop >= .04:
            trials.append(("capture_quality", {**base, "experiment": "capture_quality", "augmentation": "dihedral_capture",
                            "hypothesis": f"Simulated detail loss reduced validation macro F1 by {stress_drop:.4f}. Test mild stochastic downsampling."}))
        atomic_json(root / "registered_trials.json", {"crop_error_fraction": cross_fraction, "detail_drop_from_matching_clean": stress_drop,
                                                      "recipes": dict(trials)})
        for name, config in trials:
            candidate = experiment(state, root, config, name, lock, deadline - 420)
            if candidate:
                candidates[name] = candidate / "best_model.pt"
        for name, path in candidates.items():
            if name not in results:
                results[name] = evaluate_one(root, original, cache, frozen, indices, name, path, device)
            log(f"{name} clean {results[name]['clean']['macro_f1']:.6f}, stress {results[name]['stress_mean_macro_f1']:.6f}")
        decision = choose(root, cache, indices, results)
        decision["calibration"] = calibration(root, cache, decision["selected"])
        atomic_json(root / "decision.json", decision)
        diagnostics(root, original, frozen, cache)
    final = bundle(root, original, decision, results)
    field = external(root, original, final, frozen)
    report(root, original, final, frozen, cache, results, decision, field)
    log(f"Delivered {decision['selected']}. Historical test remained sealed for this study.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--original", type=Path, required=True)
    args = parser.parse_args()
    with (args.root / "refinement.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(2, "A refinement coordinator is already active.\n")
        run(args.root.resolve(), args.original.resolve(), lock)


if __name__ == "__main__":
    main()
