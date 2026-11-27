"""Compare the matched wheat pilots on registered development data only."""

import argparse
from collections import Counter
from pathlib import Path
from statistics import mean

import torch

from .common import ROOT, atomic_json, sha256, utc_now, write_csv
from .data import PixelCache, release
from .evaluate_rice_field_study import ARMS, POLICY, field_score, receipt
from .inference import Predictor
from .nwrd_wheat_diagnostic import TARGET
from .scoring import PredictionScores
from .train import device_for, evaluate
from .upload_study import ARTIFACT, read


PLAN = ROOT / "configs/leafcheck_wheat_field_study_v1.json"


def registered_files(plan, frozen):
    records = {}
    for name in ("training", "validation", "rice_guard"):
        pin = plan[name]
        path = ROOT / pin["path"]
        if sha256(path) != pin["sha256"]:
            raise ValueError(f"Changed {name} membership")
        records[name] = read(path)
        if records[name]["base_fingerprint"] != frozen["fingerprint"]:
            raise ValueError(f"Changed base training release for {name}")
    train = records["training"]["members"]
    wheat, rice = records["validation"]["records"], records["rice_guard"]["records"]
    combined = train + wheat + rice
    if (len({r["sha256"] for r in combined}) != len(combined)
            or len(rice) != 257 or len(wheat) != 25 or records["validation"]["test_members_used"] != 0
            or any(r["class_name"] != TARGET or not r["mask_pixels"] or not r["member"].startswith("train/images/") for r in wheat)
            or Counter(r["class_name"] for r in train) != plan["source_counts"]):
        raise ValueError("The registered development sources overlap or changed")
    for row in wheat + rice:
        if sha256(ROOT / row["path"]) != row["sha256"]:
            raise ValueError(f"Changed diagnostic original {row['member']}")
    return len(train), wheat, rice


def wheat_score(predictor, rows):
    predictions = []
    for row in rows:
        result = predictor.predict(ROOT / row["path"])
        scores = result["class_scores"]
        ranking = sorted(scores, key=scores.__getitem__, reverse=True)
        predictions.append({**row, "predicted": result["label"], "target_rank": ranking.index(TARGET) + 1,
                            "top_score": scores[ranking[0]], "target_score": scores[TARGET]})

    def summary(selected):
        return {"support": len(selected), "target_top1": sum(r["target_rank"] == 1 for r in selected),
                "target_top3": sum(r["target_rank"] <= 3 for r in selected),
                "wrong_crop": sum(not r["predicted"].startswith("wheat__") for r in selected)}

    metrics = summary(predictions)
    metrics["by_day"] = {day: summary([row for row in predictions if row["group"] == day])
                         for day in sorted({row["group"] for row in rows})}
    metrics["predicted_labels"] = Counter(row["predicted"] for row in predictions)
    return metrics, predictions


def paired_changes(reference, candidate):
    if [r["sha256"] for r in reference] != [r["sha256"] for r in candidate]:
        raise ValueError("The paired wheat predictions do not use the same originals")
    target = Counter()
    crop = Counter()
    for before, after in zip(reference, candidate, strict=True):
        target[(before["predicted"] == TARGET, after["predicted"] == TARGET)] += 1
        crop[(before["predicted"].startswith("wheat__"), after["predicted"].startswith("wheat__"))] += 1
    return {name: {"became_correct": counts[False, True], "became_incorrect": counts[True, False],
                   "both_correct": counts[True, True], "both_incorrect": counts[False, False]}
            for name, counts in (("target", target), ("crop", crop))}


def compare(run, output):
    output.mkdir(parents=True, exist_ok=True)
    result = output / "result.json"
    if result.exists():
        raise FileExistsError(result)
    torch.set_num_threads(4)
    device = device_for("auto")
    frozen, plan = release(), read(PLAN)
    count, wheat, rice = registered_files(plan, frozen)
    if sha256(ARTIFACT / "model.pt") != plan["reference_sha256"]:
        raise ValueError("The saved deployment differs from the comparison reference")
    cached = PixelCache("val", plan["input_size"], frozen)
    configs = {arm: read(ROOT / plan["configs"][arm]) for arm in ARMS}
    shared = [{k: v for k, v in configs[arm].items() if k not in {"experiment", "training_addition"}} for arm in ARMS]
    if shared[0] != shared[1]:
        raise ValueError("The two training recipes differ beyond the registered intervention")

    results, wheat_rows = {}, {}
    for name in ("deployed", *ARMS):
        validation, state = None, None
        hashes = {}
        if name == "deployed":
            predictor = Predictor(ARTIFACT, device)
        else:
            config = configs[name]
            if config["training_addition"] != {"arm": name, "manifest": plan["training"]["path"],
                                                "sha256": plan["training"]["sha256"]}:
                raise ValueError(f"Changed training input for {name}")
            state = receipt(run, name, config, frozen["fingerprint"], 59008 + count, plan)
            predictor = Predictor(run / name / "best_model.pt", device)
            if predictor.metadata["selected_epoch"] != state["best"]["epoch"]:
                raise ValueError(f"Selected epoch mismatch for {name}")
            predictor.scoring_model = PredictionScores(predictor.model, POLICY).to(device).eval()
            metrics, predictions = evaluate(predictor.scoring_model, cached, predictor.spec, device, predictor.classes,
                                            128, keep_predictions=True)
            master_csv = output / f"{name}-master-validation-predictions.csv"
            master_metrics = output / f"{name}-master-validation-metrics.json"
            write_csv(master_csv, predictions)
            atomic_json(master_metrics, metrics)
            hashes.update(master=sha256(master_csv), master_metrics=sha256(master_metrics))
            validation = {k: metrics[k] for k in ("accuracy", "macro_f1", "loss", "correct", "sample_count")}
            validation["wheat_per_class"] = [r for r in metrics["per_class"] if r["class_name"].startswith("wheat__")]
            validation["wheat_macro_f1"] = mean(r["f1"] for r in validation["wheat_per_class"])
        if predictor.classes != frozen["classes"]:
            raise ValueError(f"Class ordering changed for {name}")
        wheat_metrics, wheat_predictions = wheat_score(predictor, wheat)
        wheat_rows[name] = wheat_predictions
        rice_metrics, rice_predictions = field_score(predictor, rice)
        for source, predictions in (("wheat", wheat_predictions), ("rice", rice_predictions)):
            path = output / f"{name}-{source}-predictions.csv"
            write_csv(path, predictions)
            hashes[source] = sha256(path)
        results[name] = {"checkpoint_sha256": sha256(predictor.path), "selected_epoch": predictor.metadata["selected_epoch"],
                         "master_validation": validation, "wheat": wheat_metrics, "rice": rice_metrics,
                         "rice_mean_macro_f1": mean(r["macro_f1"] for r in rice_metrics.values()),
                         "prediction_files_sha256": hashes, "training": state}
        print(name, "stripe rust", wheat_metrics["target_top1"], "/", len(wheat), "master", validation and validation["macro_f1"], flush=True)

    reference, candidate = (results[name] for name in ARMS)
    limits = plan["advance"]
    differences = {k: candidate["master_validation"][k] - reference["master_validation"][k]
                   for k in ("macro_f1", "accuracy", "wheat_macro_f1")}
    differences.update({"target_count": candidate["wheat"]["target_top1"] - reference["wheat"]["target_top1"],
                        "target_count_vs_deployed": candidate["wheat"]["target_top1"] - results["deployed"]["wheat"]["target_top1"],
                        "wrong_crop": candidate["wheat"]["wrong_crop"] - reference["wheat"]["wrong_crop"],
                        "rice_mean_f1": candidate["rice_mean_macro_f1"] - reference["rice_mean_macro_f1"],
                        "target_count_by_date": {day: row["target_top1"] - reference["wheat"]["by_day"][day]["target_top1"]
                                                 for day, row in candidate["wheat"]["by_day"].items() if row["support"] >= 10}})
    checks = {"master_macro_f1": differences["macro_f1"] >= limits["min_master_macro_f1_delta"],
              "master_accuracy": differences["accuracy"] >= limits["min_master_accuracy_delta"],
              "master_wheat_macro_f1": differences["wheat_macro_f1"] >= limits["min_master_wheat_macro_f1_delta"],
              "target_count": differences["target_count"] >= limits["min_target_count_gain"],
              "target_count_vs_deployed": differences["target_count_vs_deployed"] >= limits["min_target_count_vs_deployed"],
              "wrong_crop": differences["wrong_crop"] <= limits["max_wrong_crop_increase"],
              "capture_dates": min(differences["target_count_by_date"].values()) >= -limits["max_loss_per_supported_date"],
              "rice_transfer": differences["rice_mean_f1"] >= limits["min_rice_mean_f1_delta"]}
    atomic_json(result, {"recorded_utc": utc_now(), "plan_sha256": sha256(PLAN), "device": str(device),
                        "master_fingerprint": frozen["fingerprint"], "results": results, "differences": differences,
                        "paired_wheat_changes": {name: paired_changes(wheat_rows[name], wheat_rows["new_field"])
                                                 for name in ("matched_repeat", "deployed")},
                        "checks": checks, "advance": all(checks.values()), "deployment_changed": False,
                        "course_test_opened": False, "publisher_test_opened": False})
    print(differences, checks, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    compare(args.run, args.output)
