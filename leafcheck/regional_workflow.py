"""Run the bounded regional study. All development actions use train and validation only."""

import argparse
import csv
import fcntl
import json
import math
import os
from pathlib import Path
import shutil
import signal
import statistics
import subprocess
import sys
import time

import numpy as np
import torch

from .common import atomic_json, better, hardware, metrics_from_matrix, seed_everything, sha256, utc_now
from .data import PixelCache, split_rows
from .model import LeafCNN
from .preprocessing import prepare_batch
from .regional_data import directory, prepare, release
from .train import device_for

RESOLUTION = 224


def read(path):
    return json.loads(path.read_text())


def log(message):
    print(f"{utc_now()} {message}", flush=True)


def probe(frozen, cache, model_config, spec, device):
    """Check metrics, actual accelerator updates and elapsed time on full-sized inputs."""
    from .common import atomic_checkpoint
    directory_ = Path(cache)
    data = PixelCache("train", RESOLUTION, frozen, directory=directory_)
    seed_everything(434)
    generator = np.random.default_rng(434)
    model = LeafCNN(**model_config).to(device=device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
    criterion = torch.nn.CrossEntropyLoss()
    class_indices = sorted(range(len(frozen["classes"])), key=lambda i: -int((data.labels == i).sum()))[:6]
    tiny = np.concatenate([generator.choice(np.flatnonzero(data.labels == i), 8, replace=False) for i in class_indices])
    raw, labels = data.batch(tiny)
    labels = labels.to(device)
    fixed = prepare_batch(raw, spec, device)
    model.train()
    original = model.classifier[-1].weight.detach().clone()
    losses = []
    for _ in range(32):
        optimizer.zero_grad(set_to_none=True)
        logits = model(fixed)
        loss = criterion(logits, labels)
        losses.append(loss.item())
        loss.backward()
        gradient = model.classifier[-1].weight.grad
        if not torch.isfinite(gradient).all().item():
            raise RuntimeError("Accelerator smoke test produced invalid gradients")
        optimizer.step()
    if logits.shape != (48, 125) or not losses[-1] < .5 * losses[0] or torch.equal(original, model.classifier[-1].weight):
        raise RuntimeError(f"Fixed training batch failed to learn: {losses[0]} to {losses[-1]}")
    smoke_path = directory_ / "smoke_weights.pt"
    atomic_checkpoint(smoke_path, {name: value.cpu() for name, value in model.state_dict().items()})
    model.eval()
    restored = LeafCNN(**model_config).to(device=device, memory_format=torch.channels_last).eval()
    restored.load_state_dict(torch.load(smoke_path, map_location="cpu", weights_only=True))
    with torch.inference_mode():
        torch.testing.assert_close(restored(fixed), model(fixed), rtol=1e-4, atol=1e-5)
    known = metrics_from_matrix([[3, 1], [1, 0]], ["a", "b"])
    assert math.isclose(known["accuracy"], .6) and math.isclose(known["macro_f1"], .375)

    timings = {}
    for size in (96, 128, 160):
        seconds = []
        for i in range(11):
            started = time.perf_counter()
            raw, labels = data.batch(generator.integers(0, len(data), size))
            inputs = prepare_batch(raw, spec, device, "dihedral_color")
            model.train()
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(inputs), labels.to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5., foreach=False)
            optimizer.step()
            if device.type == "mps":
                torch.mps.synchronize()
            if i >= 3:
                seconds.append(time.perf_counter() - started)
        timings[size] = size / statistics.median(seconds)
    # Require a material speed advantage before departing from the validated batch size.
    fastest = max(timings, key=timings.get)
    size = fastest if timings[fastest] > 1.10 * timings[128] else 128
    return {"device": str(device), "loss_first": losses[0], "loss_last": losses[-1],
            "tiny_images": len(tiny), "weight_change_and_reload": True, "metrics_check": True,
            "batch_throughput": timings, "batch_size": size,
            "approx_epoch_seconds": len(data) / timings[size] * 1.38}


def wait_for_trial(child, deadline, resource_guard):
    while True:
        remaining = deadline - time.time()
        interval = min(remaining, 55) if resource_guard else remaining
        try:
            return child.wait(timeout=max(0, interval)), None
        except subprocess.TimeoutExpired:
            reason = "time budget" if time.time() >= deadline else resource_guard()
            if reason:
                if child.poll() is None:
                    child.send_signal(signal.SIGTERM)
                child.wait()
                return child.returncode, reason


def experiment(plan, root, config, name, lock, time_limit, resource_guard=None):
    run = root / "experiments" / name
    config_path = root / "configs" / f"{name}.json"
    if config_path.exists():
        config = read(config_path)
    else:
        atomic_json(config_path, config)
    status = run / "status.json"
    if status.exists() and read(status)["state"] == "complete":
        return run
    log(f"Training {name} for at most {config['max_epochs']} epochs")
    output = root / "logs" / f"{name}.log"
    for attempt in range(2):
        command = [sys.executable, "-m", "leafcheck.train", "--run", str(run)]
        if (run / "last.pt").exists():
            command.append("--resume")
        elif run.exists():
            displaced = run.with_name(run.name + f".startup-failed-{time.time_ns()}")
            run.rename(displaced)
            log(f"Preserved incomplete startup at {displaced}")
            command.extend(["--config", str(config_path)])
        else:
            command.extend(["--config", str(config_path)])
        allowance = time_limit - time.time()
        if allowance <= 0:
            break
        try:
            env = {**os.environ, "PYTHONUNBUFFERED": "1"}
            with output.open("a") as stream:
                child = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT, env=env,
                                         pass_fds=(lock.fileno(),))
                try:
                    exit_code, interrupted = wait_for_trial(child, time_limit, resource_guard)
                    if interrupted:
                        plan["interruption"] = interrupted
                        log(f"{name} paused for {interrupted}. Its latest update is resumable.")
                        break
                except KeyboardInterrupt:
                    if child.poll() is None:
                        child.send_signal(signal.SIGTERM)
                        child.wait()
                    raise
        finally:
            if status.exists():
                plan["run_states"][name] = read(status)
                atomic_json(root / "workflow.json", plan)
        if exit_code == 0 and status.exists() and read(status)["state"] == "complete":
            return run
        log(f"{name} exited with {exit_code}. See {output}. Attempt {attempt + 1} of 2.")
        if exit_code == 0:
            break
    return None


def run(root, dataset, hours, lock):
    release_data = release(dataset)
    cache_root = root / "cache"
    workflow = root / "workflow.json"
    plan = read(workflow) if workflow.exists() else {
        "started_utc": utc_now(), "deadline_unix": time.time() + hours * 3600,
        "dataset_fingerprint": release_data["fingerprint"], "run_states": {},
        "selection": "Completed v2 runs only. Validation macro F1; validation loss tie-break within 1e-6; earlier run through exact tie.",
        "field_policy": "Compare single view and eight-view mean on validation. Require +0.002 macro F1 and <=500 ms warm CPU p95 for eight views.",
    }
    if plan["dataset_fingerprint"] != release_data["fingerprint"]:
        raise ValueError("The workflow is bound to its recorded regional release")
    atomic_json(workflow, plan)
    artifact = root / "final"
    if (artifact / "freeze.json").exists():
        log("Selection is frozen. Completing or verifying only the frozen test and inference.")
        from .regional_evaluate import finalize
        finalize(root, release_data)
        return
    cache = prepare(release_data, cache_root, RESOLUTION)
    spec = read(cache / "preprocessing.json")
    model_config = {"architecture": "residual_v1", "channels": [24, 48, 96, 192], "num_classes": 125, "dropout": .2}
    device = device_for("auto")
    torch.set_num_threads(4)
    probe_path = root / "benchmark.json"
    if not probe_path.exists():
        benchmark = probe(release_data, cache, model_config, spec, device)
        atomic_json(probe_path, {**benchmark, "hardware": hardware(), "python": sys.version,
                                 "torch": str(torch.__version__), "cpu_logical_cores": os.cpu_count(),
                                 "free_disk_bytes": shutil.disk_usage(root).free})
    benchmark = read(probe_path)
    log(f"Probe passed on {benchmark['device']}, batch {benchmark['batch_size']}, "
        f"throughput {benchmark['batch_throughput'][str(benchmark['batch_size'])]:.1f} images/s")
    deadline = plan["deadline_unix"]
    remaining = deadline - time.time()
    baseline_epochs = min(64, max(18, int(.45 * remaining / benchmark["approx_epoch_seconds"])))
    base = {
        "experiment": "regional125-v2-residual-224", "hypothesis": "The tested residual architecture and 224px inputs retain fine leaf signals. Moderate imbalance weighting prioritizes macro F1.",
        "seed": 434, "device": str(device), "cpu_threads": 4, "input_size": RESOLUTION, "model": model_config,
        "batch_size": benchmark["batch_size"], "validation_batch_size": 256,
        "learning_rate": .002, "weight_decay": .0001, "gradient_clip": 5., "augmentation": "dihedral_color",
        "class_weight_power": .5, "label_smoothing": 0., "max_epochs": baseline_epochs,
        "min_epochs": min(24, baseline_epochs), "patience": 10, "early_min_delta": .001,
        "regional_dataset": {"root": str(dataset), "cache_root": str(cache_root), "fingerprint": release_data["fingerprint"]},
    }
    baseline = experiment(plan, root, base, "v2-baseline", lock, deadline - 900)
    if baseline is None:
        raise RuntimeError("Baseline did not finish. Review its recorded status and resumable checkpoint.")
    base = read(baseline / "config.json")
    status = read(baseline / "status.json")
    with (baseline / "history.csv").open() as file:
        history = list(csv.DictReader(file))
    seconds = statistics.median(float(row["epoch_seconds"]) for row in history[3:] or history)
    val = read(baseline / "validation_metrics.json")
    rare = [row["f1"] for row in val["per_class"] if row["support"] < 20]
    with (baseline / "class_weights.json").open() as file:
        class_weights = json.load(file)
    rare_f1 = statistics.mean(rare)
    training_gap = float(history[status["best"]["epoch"] - 1]["train_macro_f1"]) - val["macro_f1"]
    challenger = dict(base)
    if rare_f1 < .75 * val["macro_f1"]:
        challenger["class_weight_power"] = .7
        hypothesis = f"Rare validation labels had mean F1 {rare_f1:.6f} versus overall {val['macro_f1']:.6f}. Test stronger training-frequency weighting."
    elif training_gap > .10:
        challenger["weight_decay"] = .001
        hypothesis = f"Training macro F1 exceeded validation by {training_gap:.6f} at the selected epoch. Test stronger weight decay."
    else:
        challenger["crop_loss_weight"] = .15
        hypothesis = "Test a small auxiliary loss on the sum of scores assigned to the true crop."
    challenger["hypothesis"] = hypothesis
    challenger["experiment"] = "regional125-v2-targeted"
    compare = {"baseline": str(baseline), "measured_epoch_seconds": seconds, "rare_validation_mean_f1": rare_f1,
               "rare_validation_labels": len(rare), "train_validation_gap": training_gap,
               "class_weight_range": [min(class_weights.values()), max(class_weights.values())],
               "challenger_config": challenger}
    atomic_json(root / "comparison_plan.json", compare)
    candidates = [baseline]
    target_budget = deadline - time.time() - 1200
    target_config = root / "configs/v2-targeted.json"
    if target_config.exists() or target_budget >= base["max_epochs"] * seconds * 1.12:
        improved = experiment(plan, root, challenger, "v2-targeted", lock, deadline - 960)
        if improved:
            candidates.append(improved)
    else:
        log("Available time cannot support the full matched targeted run. Continuing with the verified baseline.")

    # Only run v1 when there is time for a fully matched supplemental-data comparison.
    parent = dataset.with_name("leafcheck_upstate_master_v1")
    if parent.is_dir() and deadline - time.time() - 1200 >= base["max_epochs"] * seconds * 1.13 + 480:
        earlier = release(parent)
        assert earlier["class_to_idx"] == release_data["class_to_idx"]
        for split in ("val", "test"):
            assert split_rows(split, parent) == split_rows(split, dataset)
        prepare(earlier, cache_root, RESOLUTION)
        v1_config = {**base, "experiment": "regional125-v1-matched-data-reference",
                     "hypothesis": "Same training recipe and evaluation membership, with the v1 training data.",
                     "regional_dataset": {**base["regional_dataset"], "root": str(parent), "fingerprint": earlier["fingerprint"]}}
        experiment(plan, root, v1_config, "v1-data-reference", lock, deadline - 960)
    winner = baseline
    for candidate in candidates[1:]:
        if better(read(candidate / "validation_metrics.json"), read(winner / "validation_metrics.json")):
            winner = candidate
    log(f"Validation selected {winner.name}")
    from .regional_evaluate import finalize
    finalize(root, release_data, winner)
    log("Frozen model, evaluation and inference verification complete")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--hours", type=float, default=7.5)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    (output / "logs").mkdir(exist_ok=True)
    with (output / "workflow.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(2, "Another workflow or trainer owns this study.\n")
        run(output, args.dataset.resolve(), args.hours, lock)


if __name__ == "__main__":
    main()
