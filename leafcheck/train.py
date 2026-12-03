"""Development training: this module only opens the training and validation splits."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import random
import shutil
import signal
import time
import numpy as np
import torch
from torch import nn
from .common import (ROOT, RUNS, atomic_checkpoint, atomic_json, better, environment,
                     metrics_from_matrix, seed_everything, sha256, update_matrix, utc_now, write_csv)
from .data import PixelCache, cache_path, release, split_rows
from .feature_style import forward_style
from .model import LeafCNN
from .preprocessing import prepare_batch


def device_for(name):
    if name == "auto":
        name = "mps" if torch.backends.mps.is_available() else "cpu"
    return torch.device(name)


def regional_group_weights(rows, label_indices, manifest_rows):
    """Reduce repeated base views while preserving the effective weight of every label."""
    source = {row["image_id"]: row["source"] for row in manifest_rows}
    # The retained training lineage has specimen/near-duplicate clusters. Other
    # regional sources may use one group ID for a complete publisher collection.
    groups = [(row["group_id"], row["class_name"]) if source[row["image_id"]] == "retained88"
              and row["group_id"].startswith("grp_") else None for row in rows]
    counts = Counter(group for group in groups if group is not None)
    factors = np.asarray([(min(1., (3 / counts[group]) ** .35) if group is not None else 1.)
                          for group in groups], dtype=np.float32)
    labels = np.asarray(label_indices)
    return (factors * (np.bincount(labels)[labels] / np.bincount(labels, weights=factors)[labels])).astype(np.float32)


def cpu_state(model):
    return {key: value.detach().to("cpu", copy=True) for key, value in model.state_dict().items()}


def rng_state():
    numpy_state = np.random.get_state()
    return {"python": random.getstate(), "torch": torch.get_rng_state(),
            "mps": torch.mps.get_rng_state() if torch.backends.mps.is_available() else None,
            "numpy": [numpy_state[0], numpy_state[1].tolist(), *numpy_state[2:]]}


def restore_rng(state):
    random.setstate(state["python"]); torch.set_rng_state(state["torch"])
    numpy_state = state["numpy"]
    np.random.set_state((numpy_state[0], np.asarray(numpy_state[1], dtype=np.uint32), *numpy_state[2:]))
    if state["mps"] is not None and torch.backends.mps.is_available():
        torch.mps.set_rng_state(state["mps"])


def crop_marginal_loss(logits, targets, same_crop):
    """Negative log probability assigned to the target crop."""
    same_crop_logits = logits.masked_fill(~same_crop[targets], -torch.inf)
    return torch.logsumexp(logits, dim=1) - torch.logsumexp(same_crop_logits, dim=1)


def training_mode(model, freeze_batchnorm_statistics=False):
    model.train()
    if freeze_batchnorm_statistics:
        # Preserve the reference running statistics. Affine weights still receive gradients.
        for layer in model.modules():
            if isinstance(layer, nn.BatchNorm2d):
                layer.eval()


@torch.inference_mode()
def evaluate(model, cache, spec, device, classes, batch_size=256, keep_predictions=False):
    model.eval()
    matrix = np.zeros((len(classes), len(classes)), np.int64)
    loss_sum = 0.0; predictions = []
    for start in range(0, len(cache), batch_size):
        indices = np.arange(start, min(start + batch_size, len(cache)))
        raw, labels = cache.batch(indices)
        logits = model(prepare_batch(raw, spec, device))
        assert logits.shape == (len(labels), len(classes))
        loss = nn.functional.cross_entropy(logits, labels.to(device), reduction="sum")
        if not torch.isfinite(loss).item():
            raise FloatingPointError("Nonfinite evaluation loss")
        loss_sum += loss.item()
        probabilities = logits.softmax(1).cpu()
        scores, predicted = probabilities.max(1)
        update_matrix(matrix, labels.numpy(), predicted.numpy())
        if keep_predictions:
            for offset, index in enumerate(indices):
                row = cache.rows[index]
                predictions.append({"image_id": row["image_id"], "image_path": row["output_relative_path"],
                                    "group_id": row["group_id"], "actual_index": int(labels[offset]),
                                    "actual_class": classes[int(labels[offset])], "predicted_index": int(predicted[offset]),
                                    "predicted_class": classes[int(predicted[offset])], "score": float(scores[offset]),
                                    "correct": bool(labels[offset] == predicted[offset])})
    return metrics_from_matrix(matrix, classes, loss_sum / len(cache)), predictions


def train(config, run_dir, resume=False, max_updates=None):
    run_dir = Path(run_dir)
    if resume and (run_dir / "status.json").exists():
        status = json.loads((run_dir / "status.json").read_text())
        if status.get("state") == "complete":
            print("This procedure is already complete. Preserving its checkpoints; use a new run for a new experiment.", flush=True)
            return
    torch.set_num_threads(config.get("cpu_threads", 4))
    device = device_for(config.get("device", "auto"))
    regional = config.get("regional_dataset")
    if regional:
        from .regional_data import directory, release as regional_release
        frozen = regional_release(regional["root"])
        assert frozen["fingerprint"] == regional["fingerprint"], "Regional release changed after its freeze"
        cache = directory(regional["cache_root"], frozen, config["input_size"])
    else:
        frozen = release()
        locked = json.loads((ROOT / "data/manifests/leafcheck177_frozen.json").read_text())
        assert frozen["fingerprint"] == locked["fingerprint"], "Dataset changed after its freeze"
        cache = cache_path(config["input_size"], frozen["fingerprint"])
    classes = frozen["classes"]; size = config["input_size"]
    class_count = len(classes)
    spec = json.loads((cache / "preprocessing.json").read_text())
    train_data = PixelCache("train", size, frozen, directory=cache)
    validation = PixelCache("val", size, frozen, directory=cache)
    group_weights = None
    if config.get("regional_group_balance", False):
        if not regional:
            raise ValueError("Regional group weights require the regional manifest")
        group_weights = regional_group_weights(train_data.rows, train_data.labels, split_rows("train", frozen["root"]))
    expected = frozen.get("split_counts", {"train": 59008, "val": 16836})
    assert len(train_data) == expected["train"] and len(validation) == expected["val"]
    if regional:
        assert spec["statistics_fingerprint"] == frozen["fingerprint"] and spec["statistics_images"] == len(train_data)
    if "training_addition" in config:
        from .training_addition import PairedTrainingAddition

        train_data = PairedTrainingAddition(train_data, config["training_addition"], frozen, size, config["seed"])
    freeze_batchnorm = config.get("freeze_batchnorm_statistics", False)
    if type(freeze_batchnorm) is not bool or (freeze_batchnorm and not config.get("initial_checkpoint")):
        raise ValueError("Freezing batch normalization requires a project-trained initial checkpoint")
    if group_weights is not None:
        group_weights = torch.from_numpy(np.pad(group_weights, (0, len(train_data) - len(group_weights)), constant_values=1.)).to(device)
    seed_everything(config["seed"])
    model_config = config["model"]
    assert model_config.get("num_classes", 177) == class_count
    model = LeafCNN(**model_config).to(device=device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=.5,
                                                         patience=2, threshold=.001, threshold_mode="abs", min_lr=.00002)
    counts = np.bincount(train_data.labels, minlength=class_count)
    power = config.get("class_weight_power", 0.0)
    weights = np.clip((counts.mean() / counts) ** power, .2, 5.0)
    weights /= np.sum(weights * counts) / len(train_data)
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device),
                                  reduction="none", label_smoothing=config.get("label_smoothing", 0.0))
    crop_loss_weight = config.get("crop_loss_weight", 0.0)
    if not math.isfinite(crop_loss_weight) or crop_loss_weight < 0:
        raise ValueError("Crop loss weight must be finite and nonnegative")
    same_crop = None
    if crop_loss_weight:
        crops = np.array([label.split("__", 1)[0] for label in classes])
        same_crop = torch.from_numpy(crops[:, None] == crops).to(device)
    style_probability = config.get("feature_style_probability", 0.0)
    style_alpha = config.get("feature_style_alpha", 0.1)
    if not 0 <= style_probability <= 1 or not math.isfinite(style_alpha) or style_alpha <= 0:
        raise ValueError("Feature style mixing requires a probability in [0, 1] and a positive alpha")
    if style_probability and model_config["architecture"] != "residual_v1":
        raise ValueError("Feature style mixing expects the residual stage layout")
    history = []; best = None; epoch = 1; next_batch = 0
    matrix = np.zeros((class_count, class_count), np.int64); loss_sum = 0.0; seen = 0
    early_score = -1.0; meaningful_epoch = 0; total_steps = 0; accumulated_seconds = 0.0; epoch_elapsed = 0.0
    if resume:
        checkpoint = torch.load(run_dir / "last.pt", map_location="cpu", weights_only=True)
        assert checkpoint["config"] == config and checkpoint["dataset_fingerprint"] == frozen["fingerprint"]
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer"]); scheduler.load_state_dict(checkpoint["scheduler"])
        epoch = checkpoint["epoch"]; next_batch = checkpoint["next_batch"]
        matrix = np.asarray(checkpoint["train_matrix"], np.int64)
        loss_sum = checkpoint["train_loss_sum"]; seen = checkpoint["train_seen"]
        history = checkpoint["history"]; best = checkpoint["best"]
        early_score = checkpoint["early_score"]; meaningful_epoch = checkpoint["meaningful_epoch"]
        total_steps = checkpoint["total_steps"]; accumulated_seconds = checkpoint["training_seconds"]
        epoch_elapsed = checkpoint.get("epoch_elapsed_seconds", 0.0)
        restore_rng(checkpoint["rng"])
    else:
        if initial := config.get("initial_checkpoint"):
            path = Path(initial["path"])
            if sha256(path) != initial["sha256"]:
                raise ValueError("Initial checkpoint failed its declared hash")
            parent = torch.load(path, map_location="cpu", weights_only=True)
            if not regional or parent["dataset_fingerprint"] != frozen["fingerprint"] or any(
                parent[key] != value for key, value in (
                    ("model_config", model_config), ("class_to_idx", frozen["class_to_idx"]), ("preprocessing", spec)
                )
            ):
                raise ValueError("Refinement requires the parent architecture, release and preprocessing")
            model.load_state_dict(parent["model_state_dict"], strict=True)
        run_dir.mkdir(parents=True, exist_ok=False)
        atomic_json(run_dir / "config.json", config)
        atomic_json(run_dir / "environment.json", environment(device))
        atomic_json(run_dir / "dataset.json", frozen)
        atomic_json(run_dir / "preprocessing.json", spec)
        atomic_json(run_dir / "class_to_idx.json", frozen["class_to_idx"])
        atomic_json(run_dir / "class_weights.json", dict(zip(classes, weights.tolist())))
        shutil.copytree(ROOT / "leafcheck", run_dir / "source/leafcheck", ignore=shutil.ignore_patterns("__pycache__"))
    stop = {"requested": False}
    def request_stop(signum, frame):
        stop["requested"] = True
    signal.signal(signal.SIGINT, request_stop); signal.signal(signal.SIGTERM, request_stop)
    began = time.perf_counter(); updates_this_call = 0

    def save_resume(current_epoch, offset):
        atomic_checkpoint(run_dir / "last.pt", {
            "format_version": 1, "config": config, "dataset_fingerprint": frozen["fingerprint"],
            "model_state_dict": cpu_state(model), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
            "rng": rng_state(), "epoch": current_epoch, "next_batch": offset,
            "train_matrix": matrix.tolist(), "train_loss_sum": loss_sum, "train_seen": seen,
            "history": history, "best": best, "early_score": early_score, "meaningful_epoch": meaningful_epoch,
            "total_steps": total_steps, "training_seconds": accumulated_seconds + time.perf_counter() - began,
            "epoch_elapsed_seconds": epoch_elapsed + time.perf_counter() - epoch_started if offset else 0.0})

    parameters = sum(p.numel() for p in model.parameters())
    print(json.dumps({"run": str(run_dir), "device": str(device), "parameters": parameters,
                      "train_images": len(train_data), "validation_images": len(validation),
                      "dataset_fingerprint": frozen["fingerprint"], "resume_epoch": epoch, "resume_batch": next_batch}), flush=True)
    batch_size = config["batch_size"]; batches = math.ceil(len(train_data) / batch_size)
    current_epoch = epoch - 1
    reason = "completed declared maximum epoch budget"
    for current_epoch in range(epoch, config["max_epochs"] + 1):
        if current_epoch > config["min_epochs"] and current_epoch - 1 - meaningful_epoch >= config["patience"]:
            current_epoch -= 1
            reason = "early stopping after validation macro-F1 plateau"
            break
        epoch_started = time.perf_counter()
        order = np.random.default_rng(config["seed"] + current_epoch * 100003).permutation(len(train_data))
        training_mode(model, freeze_batchnorm)
        maximum_gradient = 0.0
        for batch in range(next_batch, batches):
            indices = order[batch * batch_size:(batch + 1) * batch_size]
            raw, labels = train_data.batch(indices)
            inputs = prepare_batch(raw, spec, device, config["augmentation"])
            optimizer.zero_grad(set_to_none=True)
            if style_probability:
                # Use a separate stream so mixing does not advance the image augmentation RNG.
                style_rng = np.random.default_rng([config["seed"], current_epoch, batch])
                logits = forward_style(model, inputs, style_rng, style_probability, style_alpha)
            else:
                logits = model(inputs)
            targets = labels.to(device)
            losses = loss_fn(logits, targets)
            if group_weights is not None:
                losses = losses * group_weights[torch.from_numpy(indices).to(device)]
            loss = losses.mean()
            if same_crop is not None:
                loss = loss + crop_loss_weight * crop_marginal_loss(logits, targets, same_crop).mean()
            if not torch.isfinite(loss).item():
                raise FloatingPointError("Nonfinite training loss; last valid checkpoint is preserved")
            loss.backward()
            norm = nn.utils.clip_grad_norm_(model.parameters(), config.get("gradient_clip", 5.0), foreach=False, error_if_nonfinite=True)
            maximum_gradient = max(maximum_gradient, norm.item())
            optimizer.step()
            loss_sum += loss.item() * len(indices); seen += len(indices)
            update_matrix(matrix, labels.numpy(), logits.detach().argmax(1).cpu().numpy())
            total_steps += 1; updates_this_call += 1
            if (batch + 1) % 100 == 0:
                save_resume(current_epoch, batch + 1)
                print(f"epoch {current_epoch} batch {batch + 1}/{batches}; loss {loss_sum / seen:.4f}; {seen:,} images", flush=True)
            if stop["requested"] or (max_updates is not None and updates_this_call >= max_updates):
                save_resume(current_epoch, batch + 1)
                atomic_json(run_dir / "status.json", {"state": "interrupted", "epoch": current_epoch,
                            "next_batch": batch + 1, "total_steps": total_steps, "saved_utc": utc_now()})
                print("Saved resumable checkpoint at a completed update.", flush=True)
                return
        assert seen == len(train_data), "An epoch must visit every training image once"
        training = metrics_from_matrix(matrix, classes, loss_sum / seen)
        val, predictions = evaluate(model, validation, spec, device, classes, config.get("validation_batch_size", batch_size * 2), True)
        chosen = better(val, best)
        if chosen:
            best = {"macro_f1": val["macro_f1"], "loss": val["loss"], "accuracy": val["accuracy"], "epoch": current_epoch}
            payload = {"format_version": 1, "model_version": "leafcheck125-regional-v1" if regional else "leafcheck177-v1",
                       "model_config": model_config,
                       "model_state_dict": cpu_state(model), "classes": classes, "class_to_idx": frozen["class_to_idx"],
                       "preprocessing": spec, "dataset_fingerprint": frozen["fingerprint"], "epoch": current_epoch,
                       "selection": "validation macro-F1; loss tie-break within 1e-6; earlier epoch", "validation": val,
                       "config": config, "parameters": parameters}
            if regional:
                payload["dataset"] = {key: frozen[key] for key in ("version", "split_counts")}
            atomic_checkpoint(run_dir / "best_model.pt", payload)
            atomic_json(run_dir / "validation_metrics.json", val)
            write_csv(run_dir / "validation_predictions.csv", predictions)
        if val["macro_f1"] > early_score + config.get("early_min_delta", .001):
            early_score = val["macro_f1"]; meaningful_epoch = current_epoch
        scheduler.step(val["macro_f1"])
        row = {"epoch": current_epoch, "train_loss": training["loss"], "train_accuracy": training["accuracy"],
               "train_macro_f1": training["macro_f1"], "validation_loss": val["loss"], "validation_accuracy": val["accuracy"],
               "validation_macro_f1": val["macro_f1"], "learning_rate_next": optimizer.param_groups[0]["lr"],
               "epoch_seconds": epoch_elapsed + time.perf_counter() - epoch_started, "train_images": seen,
               "maximum_gradient_norm": maximum_gradient, "selected": chosen}
        if regional:
            row["validation_weighted_f1"] = sum(item["f1"] * item["support"] for item in val["per_class"]) / len(validation)
            row["train_weighted_f1"] = sum(item["f1"] * item["support"] for item in training["per_class"]) / len(train_data)
            row["epoch_train_images_per_second"] = seen / row["epoch_seconds"]
        history.append(row); write_csv(run_dir / "history.csv", history)
        atomic_json(run_dir / f"validation_epoch_{current_epoch:03d}.json", val)
        print(json.dumps(row), flush=True)
        matrix = np.zeros((class_count, class_count), np.int64); loss_sum = 0.0; seen = 0; next_batch = 0; epoch_elapsed = 0.0
        save_resume(current_epoch + 1, 0)
        atomic_json(run_dir / "status.json", {"state": "running", "completed_epochs": current_epoch,
                    "best": best, "total_steps": total_steps, "saved_utc": utc_now()})
        if current_epoch >= config["min_epochs"] and current_epoch - meaningful_epoch >= config["patience"]:
            reason = "early stopping after validation macro-F1 plateau"
            break
    else:
        reason = "completed declared maximum epoch budget"
    # Verify the selected artifact with a fresh model on a deterministic validation batch.
    checkpoint = torch.load(run_dir / "best_model.pt", map_location="cpu", weights_only=True)
    restored = LeafCNN(**checkpoint["model_config"]).to(device=device, memory_format=torch.channels_last)
    restored.load_state_dict(checkpoint["model_state_dict"], strict=True); restored.eval()
    verified, _ = evaluate(restored, validation, spec, device, classes, config.get("validation_batch_size", batch_size * 2))
    assert abs(verified["macro_f1"] - checkpoint["validation"]["macro_f1"]) < 1e-12
    assert abs(verified["loss"] - checkpoint["validation"]["loss"]) < 1e-5
    final_status = {"state": "complete", "completed_epochs": current_epoch,
                "best": best, "total_steps": total_steps, "training_seconds": accumulated_seconds + time.perf_counter() - began,
                "stopping_reason": reason, "checkpoint_reload_verified": True, "saved_utc": utc_now()}
    lineage_path = run_dir / "lineage.json"
    if lineage_path.exists():
        lineage = json.loads(lineage_path.read_text())
        final_status["parent_run"] = lineage["parent_run"]
        final_status["additional_training_seconds"] = final_status["training_seconds"] - lineage["parent_training_seconds"]
    atomic_json(run_dir / "status.json", final_status)
    print("COMPLETE", json.dumps(best), reason, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-updates", type=int, help="Diagnostic interruption; produces a resumable checkpoint")
    args = parser.parse_args()
    config = json.loads((args.run / "config.json" if args.resume else args.config).read_text())
    train(config, args.run, args.resume, args.max_updates)


if __name__ == "__main__":
    main()
