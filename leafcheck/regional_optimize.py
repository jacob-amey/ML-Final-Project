"""Persistent, validation-only regional CNN experiment queue."""

import argparse
import csv
import fcntl
from pathlib import Path
import re
import shutil
import signal
import statistics
import subprocess
import time

import numpy as np
import torch

from .common import atomic_json, environment, hardware, sha256, utc_now, write_csv
from .data import split_rows
from .regional_refine import calibration, context, evaluate_one, paired_interval, probabilities, read, stress_indices, summarize
from .regional_refine_delivery import bundle, figures, profile
from .regional_workflow import experiment, log
from .train import device_for

METRICS = ("macro_f1", "accuracy", "weighted_f1", "balanced_accuracy", "macro_precision", "macro_recall", "crop_accuracy",
           "joint_condition_accuracy", "condition_accuracy_given_correct_crop", "worst_f1", "rare_f1", "high_confidence_errors",
           "ece", "brier", "loss", "wrong_crop", "same_crop_wrong_condition")


def bind_reference(root, name, scores, model):
    target = root / "scores" / name
    if not target.exists():
        target.symlink_to(scores, target_is_directory=True)
    result = read(target / "metrics.json")
    if target.resolve() != scores.resolve() or result["checkpoint_sha256"] != sha256(model / "model.pt"):
        raise ValueError(f"Immutable reference {name} does not match its scores")
    return result


def summarize_health(clean, classes):
    matrix = np.asarray(clean["confusion_matrix"])
    healthy = np.array([name.endswith(("__healthy", "__fresh_leaf")) for name in classes])
    return float(matrix[healthy[:, None] == healthy].sum() / matrix.sum())


def diagnoses(root, name, clean, result, frozen, training, cache):
    classes = frozen["classes"]
    matrix = np.asarray(clean["confusion_matrix"], dtype=np.int64)
    mistakes = matrix.copy()
    np.fill_diagonal(mistakes, 0)
    indices = np.argsort(mistakes, axis=None, kind="stable")[-15:][::-1]
    pairs = [{"truth": classes[i], "prediction": classes[j], "count": int(mistakes[i, j]), "truth_support": int(matrix[i].sum())}
             for i, j in zip(*np.unravel_index(indices, matrix.shape), strict=True) if mistakes[i, j]]
    support = [{**row, "train_images": int(training.get(row["class_name"], 0))} for row in clean["per_class"]]
    support.sort(key=lambda row: (row["f1"], -row["support"]))
    output = root / "analysis" / name
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "per_class.csv", support)
    scores = np.load(root / "scores" / name / "clean.npy", allow_pickle=False)
    probabilities_by_class = probabilities(scores)
    predicted = probabilities_by_class.argmax(1)
    certainty = probabilities_by_class.max(1)
    correct = predicted == cache.labels
    sources_by_id = {row["image_id"]: row.get("source") or "unknown" for row in split_rows("val", frozen["root"])}
    source_labels = np.array([sources_by_id[row["image_id"]] for row in cache.rows])
    sources = []
    for source in sorted(set(source_labels)):
        subset = np.flatnonzero(source_labels == source)
        if len(subset) < 20:
            continue
        metrics = summarize(scores[subset], cache.labels[subset], classes)
        present = [row["f1"] for row in metrics["per_class"] if row["support"]]
        sources.append({"source": source, "images": len(subset), "represented_labels": len(present), "accuracy": metrics["accuracy"],
                        "macro_f1_represented": statistics.mean(present), "crop_accuracy": metrics["crop_accuracy"],
                        "high_confidence_errors": metrics["high_confidence_errors"]})
    if sources:
        write_csv(output / "by_source.csv", sources)
    summary = {"checkpoint_sha256": result["checkpoint_sha256"], "examples": clean["sample_count"],
               "healthy_unhealthy_accuracy": summarize_health(clean, classes), "top_confusions": pairs,
               "low_score_correct_below_0.5": int((correct & (certainty < .5)).sum()), "source_results": sources,
               "lowest_f1": support[:15], "stress_macro_f1": {key: result[key]["macro_f1"] for key in ("dim", "detail", "framing")},
               **{key: clean[key] for key in METRICS}}
    (output / "matrix.npy").exists() or np.save(output / "matrix.npy", matrix, allow_pickle=False)
    atomic_json(output / "summary.json", summary)
    return summary


def priority(result):
    clean = result["clean"]
    detail_gap = result["matching_clean_stress_subset"]["macro_f1"] - result["detail"]["macro_f1"]
    rare_gap = clean["macro_f1"] - clean["rare_f1"]
    return sorted([
        {"trial": "capture_mix", "priority": detail_gap, "hypothesis": "Detail loss dominated stress. Widen the trained downsampling range and sometimes add mild spatial smoothing."},
        {"trial": "weight030", "priority": rare_gap, "hypothesis": "Stronger weighting previously missed promotion. Test milder training-frequency weights and compare rare-label recall and false positives."},
    ], key=lambda item: -item["priority"])


def candidate_config(root, name, base, recipe, anchor):
    path = root / "configs" / f"{name}.json"
    if path.exists():
        return read(path)
    overrides = {"capture_mix": {"augmentation": "dihedral_capture_mixed"}, "weight030": {"class_weight_power": .30}}
    parent = read(anchor / "config.json")
    inherited = {key: parent[key] for key in ("augmentation", "class_weight_power", "label_smoothing")}
    config = {**base, **inherited, **overrides[recipe["trial"]], "experiment": f"regional125-{name}", "hypothesis": recipe["hypothesis"],
              "initial_checkpoint": {"path": str(anchor / "model.pt"), "sha256": sha256(anchor / "model.pt")}}
    atomic_json(path, config)
    return config


def compare(root, cache, indices, name, result, incumbent_name, incumbent, rules):
    clean, reference = result["clean"], incumbent["clean"]
    delta = {key: clean[key] - reference[key] for key in ("macro_f1", "accuracy", "crop_accuracy", "rare_f1", "high_confidence_errors", "brier")}
    delta["stress_macro_f1"] = result["stress_mean_macro_f1"] - incumbent["stress_mean_macro_f1"]
    guards = delta["accuracy"] >= -rules["maximum_accuracy_loss"] and delta["crop_accuracy"] >= -rules["maximum_crop_loss"]
    primary = delta["macro_f1"] >= rules["minimum_clean_gain"] and delta["stress_macro_f1"] >= -rules["maximum_stress_loss"]
    secondary = delta["stress_macro_f1"] >= rules["minimum_stress_gain"] and delta["macro_f1"] >= -rules["maximum_clean_loss"]
    variants = ("clean",) if primary or not secondary else ("dim", "detail", "framing")
    interval = paired_interval(cache, indices, root / "scores" / incumbent_name, root / "scores" / name, variants)
    return {"reference": incumbent_name, "delta": delta, "guards_pass": guards, "interval_90": interval,
            "endpoint": "macro_f1" if variants == ("clean",) else "stress_macro_f1",
            "repeat_required": bool(guards and (primary or secondary) and interval[0] > 0)}


def resources(root):
    info = {**hardware(), "free_disk_bytes": shutil.disk_usage(root).free}
    if info["platform"].startswith("macOS"):
        battery = subprocess.check_output(["pmset", "-g", "batt"], text=True)
        match = re.search(r"(\d+)%", battery)
        info["battery_percent"] = int(match[1]) if match else None
    return info


def resource_guard(root):
    info = resources(root)
    if info["free_disk_bytes"] < 2_000_000_000:
        return "low disk space"
    battery = info.get("battery_percent")
    if battery is not None and battery < 18:
        return "battery charge below 18 percent"
    return None


def wait_for_recharge(root, deadline, on_pause, remaining_trial_seconds):
    announced = False
    while time.time() + remaining_trial_seconds + 180 < deadline:
        info = resources(root)
        battery = info.get("battery_percent")
        if info["free_disk_bytes"] < 2_000_000_000:
            return False
        if battery is None or battery >= (30 if announced else 23):
            if announced:
                log(f"Mac battery recovered to {battery} percent. Resuming the queue.")
            return True
        if info.get("power_source") != "AC Power":
            return False
        if not announced:
            log(f"Waiting on AC power for the Mac to recharge from {battery} to 30 percent.")
            on_pause()
            announced = True
        time.sleep(30)
    return False


def save_report(root, state, results, summaries, measurements):
    rows = []
    baseline = summaries["original"]
    champion = summaries[state["champion"]]
    for name, entry in state["history"].items():
        status = entry.get("status", {})
        row = {"trial": name, "decision": entry["decision"], "seed": entry["config"]["seed"],
               "parent_sha256": entry["config"]["initial_checkpoint"]["sha256"], "hypothesis": entry["config"]["hypothesis"],
               "training_seconds": status.get("training_seconds"), "completed_epochs": status.get("completed_epochs")}
        if name in results:
            data = results[name]
            row.update({key: data["clean"][key] for key in METRICS})
            row.update(stress_mean_macro_f1=data["stress_mean_macro_f1"], checkpoint_sha256=data["checkpoint_sha256"])
        rows.append(row)
    if rows:
        fields = list(dict.fromkeys(key for row in rows for key in row))
        write_csv(root / "experiments.csv", rows, fields=fields)
    lines = ["# Regional CNN optimization", "", f"State **{state['status']}**. Champion **{state['champion']}**.", "",
             "All development uses the frozen regional training and grouped validation split. The previously opened test and maize confirmation are excluded.", "",
             "| Validation metric | Original | Current champion | Change |", "|---|---:|---:|---:|"]
    for key in (*METRICS, "healthy_unhealthy_accuracy"):
        lines.append(f"| {key.replace('_', ' ')} | {baseline[key]:.6f} | {champion[key]:.6f} | {champion[key] - baseline[key]:+.6f} |")
    earlier_stress, current_stress = (results[key]["stress_mean_macro_f1"] for key in ("original", state["champion"]))
    lines.append(f"| mean simulated-capture macro F1 | {earlier_stress:.6f} | {current_stress:.6f} | {current_stress-earlier_stress:+.6f} |")
    lines.extend(["", "| CPU model performance | Original | Current champion | Change |", "|---|---:|---:|---:|"])
    for key in ("p95_ms", "sequential_images_per_second", "model_bytes", "parameters"):
        start, end = (measurements[name][key] for name in ("original", state["champion"]))
        lines.append(f"| {key.replace('_', ' ')} | {start:,.2f} | {end:,.2f} | {end-start:+,.2f} |")
    lines.extend(["", f"Original model **{results['original']['checkpoint_sha256']}**.",
                  f"Current model **{results[state['champion']]['checkpoint_sha256']}** in `{state['artifact']}`.",
                  f"Current warm CPU p95 **{measurements[state['champion']]['p95_ms']:.2f} ms** on four threads. Model bytes **{measurements[state['champion']]['model_bytes']:,}**. Parameters **{measurements[state['champion']]['parameters']:,}**.",
                  "", "| Experiment | Validation macro F1 | Stress macro F1 | Decision |", "|---|---:|---:|---|"])
    for row in rows:
        clean = f"{row['macro_f1']:.6f}" if "macro_f1" in row else "pending"
        stress = f"{row['stress_mean_macro_f1']:.6f}" if "stress_mean_macro_f1" in row else "pending"
        lines.append(f"| {row['trial']} | {clean} | {stress} | {row['decision']} |")
    minutes = sum(row["training_seconds"] or 0 for row in rows) / 60
    lines.extend(["", f"Completed **{sum(row['trial'] in results for row in rows)}** trials and recorded **{minutes:.1f}** minutes of trial training.",
                  "", "[Experiment history](state.json) · [Trial metrics](experiments.csv) · [Class reports and confusion matrices](analysis) · [Latency and size](benchmarks.json) · [Weakness register](weaknesses.json)", ""])
    lines.append("[Regional dataset audit](../model-study/reports/dataset_audit.md). Source summaries describe different label mixtures and do not isolate the effect of image source.")
    if (root / "DEMO_READINESS.md").exists():
        lines.append("\n[Final independent confirmation and app check](DEMO_READINESS.md)")
    (root / "OPTIMIZATION_REPORT.md").write_text("\n".join(lines))


def publish(root, state, results, summaries, measurements, name, status):
    if name is not None:
        state["current"] = name
    state.update(status=status, updated_utc=utc_now())
    atomic_json(root / "state.json", state)
    queue = priority(results[state["champion"]])
    atomic_json(root / "weaknesses.json", {"champion": summaries[state["champion"]], "queue": queue})
    atomic_json(root / "benchmarks.json", measurements)
    save_report(root, state, results, summaries, measurements)


def publish_candidate(root, name, anchor, decision, result):
    stage = root / "deployments" / name
    stage.mkdir(parents=True, exist_ok=True)
    for path, source in ((stage / "experiments", root / "experiments"), (stage / "protocol.json", root / "protocol.json")):
        if not path.exists():
            path.symlink_to(source, target_is_directory=source.is_dir())
    decision_path = stage / "decision.json"
    if not decision_path.exists():
        atomic_json(decision_path, decision)
    return bundle(stage, anchor, read(decision_path), {name: result})


def run(root, previous, lock, hours, maximum_trials):
    if (root / "delivery_freeze.json").exists():
        log("This study already has a delivery freeze. Use its release check or register a new study with an independent confirmation.")
        return
    parent = previous / "final"
    original = previous.parent / "model-study" / "final"
    plan = read(root / "protocol.json")
    frozen, cache = context(parent)
    if plan["champion_sha256"] != sha256(parent / "model.pt") or plan["dataset_fingerprint"] != frozen["fingerprint"]:
        raise ValueError("Study parent or frozen dataset fingerprint changed")
    indices = stress_indices(cache)
    write_csv(root / "stress_membership.csv", [cache.rows[i] for i in indices])
    counts = {}
    with (original.parent / "reports/dataset_class_support.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            if "train" in row:
                counts[row["class_name"]] = int(row["train"])
    device = device_for("auto")
    torch.set_num_threads(4)
    state_path = root / "state.json"
    state = read(state_path) if state_path.exists() else {"champion": "capture_quality", "artifact": str(parent), "history": {}}
    state["session"] = {**environment(device), "started_utc": utc_now(), "hours": hours, "trial_limit": maximum_trials}
    measurements_path = root / "benchmarks.json"
    measurements = read(measurements_path) if measurements_path.exists() else {
        "original": read(previous / "benchmarks.json")["original"], "capture_quality": read(previous / "benchmarks.json")["selected"]}
    results, summaries = {}, {}
    for name, model in (("original", original), ("capture_quality", parent)):
        results[name] = bind_reference(root, name, previous / "scores" / name, model)
        summaries[name] = diagnoses(root, name, results[name]["clean"], results[name], frozen, counts, cache)
    for name in state["history"]:
        metrics = root / "scores" / name / "metrics.json"
        if metrics.exists():
            results[name] = read(metrics)
            summaries[name] = diagnoses(root, name, results[name]["clean"], results[name], frozen, counts, cache)
    if state["champion"] not in results or results[state["champion"]]["checkpoint_sha256"] != sha256(Path(state["artifact"]) / "model.pt"):
        raise ValueError("Persistent champion identity is inconsistent")
    publish(root, state, results, summaries, measurements, None, "active")
    deadline = time.time() + hours * 3600
    base = read(root / "configs/control937.json")
    first = ["smooth937", "control937"]
    candidates = {item["trial"]: item for item in priority(results[state["champion"]])}
    queue = first + [f"{name}937" for name in candidates]
    for entry in state["history"].values():
        if entry["decision"] == "awaiting seed repeat" and entry.get("repeat") not in queue:
            queue.insert(0, entry["repeat"])
    completed_this_session = 0
    reason = "queue exhausted"
    try:
        for name in queue:
            entry = state["history"].get(name)
            if entry and entry["decision"] not in {"training", "interrupted", "failed"}:
                continue
            info = resources(root)
            if completed_this_session >= maximum_trials:
                reason = "session trial limit reached"
                break
            measured = [item["status"]["training_seconds"] / item["status"]["completed_epochs"] for item in state["history"].values()
                        if item.get("status", {}).get("state") == "complete"]
            epoch_seconds = statistics.median(measured) if measured else 170
            status_path = root / "experiments" / name / "status.json"
            already_trained = status_path.exists() and read(status_path).get("state") == "complete"
            if deadline - time.time() < (95 if already_trained else 5 * epoch_seconds + 180):
                reason = "remaining budget reserved for verified delivery"
                break
            def pause_for_power():
                publish(root, state, results, summaries, measurements, name, "waiting for charge")

            if not already_trained and not wait_for_recharge(root, deadline, pause_for_power, 5 * epoch_seconds):
                reason = "hardware resource guard reached"
                break
            if entry is None:
                path = root / "configs" / f"{name}.json"
                anchor_name, anchor = state["champion"], Path(state["artifact"])
                if path.exists():
                    config = read(path)
                    matches = [key for key, item in results.items() if item["checkpoint_sha256"] == config["initial_checkpoint"]["sha256"]]
                    if not matches:
                        raise ValueError(f"Unresolved training parent for {name}")
                    anchor_name = matches[0]
                else:
                    config = candidate_config(root, name, base, candidates[name.removesuffix("937")], anchor)
                entry = state["history"][name] = {"config": config, "reference": anchor_name, "created_utc": utc_now()}
            entry.update(decision="training", resources=info)
            publish(root, state, results, summaries, measurements, name, "active")
            while True:
                trial_state = {"run_states": {}}
                run_dir = experiment(trial_state, root, entry["config"], name, lock, deadline - 120,
                                     lambda: resource_guard(root))
                if trial_state.get("interruption") != "battery charge below 18 percent":
                    break
                entry["status"] = read(status_path) if status_path.exists() else {}
                if not wait_for_recharge(root, deadline, pause_for_power, 5 * epoch_seconds):
                    break
                publish(root, state, results, summaries, measurements, name, "active")
            if run_dir is None:
                entry["decision"] = "interrupted" if status_path.exists() and read(status_path).get("state") == "interrupted" else "failed"
                entry["status"] = read(status_path) if status_path.exists() else {}
                completed_this_session += 1
                publish(root, state, results, summaries, measurements, name, "active")
                continue
            status = read(run_dir / "status.json")
            if not status.get("checkpoint_reload_verified"):
                raise ValueError(f"Candidate {name} did not verify checkpoint reload")
            entry["status"] = status
            result = results[name] = evaluate_one(root, parent, cache, frozen, indices, name, run_dir / "best_model.pt", device)
            summaries[name] = diagnoses(root, name, result["clean"], result, frozen, counts, cache)
            # The best checkpoint shares deterministic preprocessing and scoring with its reference.
            reference = entry["reference"]
            comparison = compare(root, cache, indices, name, result, reference, results[reference], plan["selection"])
            entry["comparison"] = comparison
            sample = Path(frozen["root"]) / cache.rows[0]["output_relative_path"]
            measurements[name] = profile(run_dir / "best_model.pt", sample, plan["policy"])
            comparison["guards_pass"] &= measurements[name]["p95_ms"] <= 500
            comparison["repeat_required"] &= comparison["guards_pass"]
            if name.endswith("938"):
                preliminary = state["history"][name.removesuffix("938") + "937"]
                a = preliminary["comparison"]
                endpoint = a["endpoint"]
                effect = comparison["delta"][endpoint]
                rules = plan["selection"]
                other_guard = (comparison["delta"]["stress_macro_f1"] >= -rules["maximum_stress_loss"] if endpoint == "macro_f1"
                               else comparison["delta"]["macro_f1"] >= -rules["maximum_clean_loss"])
                minimum = rules["minimum_clean_gain" if endpoint == "macro_f1" else "minimum_stress_gain"]
                if comparison["guards_pass"] and other_guard and effect > 0 and (effect + a["delta"][endpoint]) / 2 >= minimum and reference == state["champion"]:
                    winner = name.removesuffix("938") + "937"
                    calibration_result = calibration(root, cache, winner)
                    finished = publish_candidate(root, winner, parent, {"selected": winner, "calibration": calibration_result,
                                                 "initial_comparison": a, "repeat_comparison": comparison}, results[winner])
                    state.update(champion=winner, artifact=str(finished))
                    entry["decision"] = "confirmed promotion"
                    preliminary["decision"] = "promoted after repeat"
                else:
                    entry["decision"] = "repeat missed promotion"
                    preliminary["decision"] = "not confirmed by repeat"
            elif comparison["repeat_required"] and reference == state["champion"]:
                repeat = name.removesuffix("937") + "938"
                entry.update(decision="awaiting seed repeat", repeat=repeat)
                target = root / "configs" / f"{repeat}.json"
                if not target.exists():
                    atomic_json(target, {**entry["config"], "seed": 938, "experiment": f"regional125-{repeat}"})
                next_index = queue.index("control937") if name == "smooth937" else queue.index(name)
                queue.insert(next_index + 1, repeat)
            else:
                entry["decision"] = "retained existing champion"
            if name in first and all(k in results for k in first):
                state["matched_smoothing_control"] = compare(root, cache, indices, "smooth937", results["smooth937"],
                                                            "control937", results["control937"], plan["selection"])
            completed_this_session += 1
            publish(root, state, results, summaries, measurements, name, "active")
            log(f"{name}: clean F1 {result['clean']['macro_f1']:.6f}, stress F1 {result['stress_mean_macro_f1']:.6f}, {entry['decision']}")
    except KeyboardInterrupt:
        reason = "graceful stop requested"
        if state.get("current") in state["history"]:
            entry = state["history"][state["current"]]
            if entry["decision"] == "training":
                entry["decision"] = "interrupted"
    except Exception as error:
        reason = f"coordinator error: {error}"
        raise
    finally:
        state["stop_reason"] = reason
        publish(root, state, results, summaries, measurements, None, "idle")
        histories = {name: data for name, data in results.items() if name in state["history"]}
        if histories:
            calibration_result = calibration(root, cache, state["champion"])
            atomic_json(root / "calibration.json", calibration_result)
            figures(root, histories, calibration_result)
        log(f"{reason}. Champion {state['champion']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--hours", default=8., type=float)
    parser.add_argument("--max-trials", default=6, type=int)
    parser.add_argument("--wait-for-owner", action="store_true", help="Wait for an existing lock owner to exit before running")
    options = parser.parse_args()
    if not (0 < options.hours <= 72 and options.max_trials > 0):
        parser.error("Choose a positive runtime up to 72 hours and a positive trial limit")
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    with (options.root / "optimization.lock").open("a") as lock:
        try:
            flags = fcntl.LOCK_EX if options.wait_for_owner else fcntl.LOCK_EX | fcntl.LOCK_NB
            fcntl.flock(lock, flags)
        except BlockingIOError:
            parser.exit(2, "A regional coordinator or trainer already owns this study.\n")
        except KeyboardInterrupt:
            parser.exit(130, "Stopped while waiting for the existing trainer.\n")
        run(options.root.resolve(), options.previous.resolve(), lock, options.hours, options.max_trials)


if __name__ == "__main__":
    main()
