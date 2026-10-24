from __future__ import annotations

import argparse
import json
import platform
import random
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

from common import (ROOT, baseline_path, config, grouped_inner_split,
                    fit_task_statistics, load_prepared, pair_fold,
                    training_graph_edges)
from model import FeatureAttentiveGATv2


def main() -> int:
    ap = argparse.ArgumentParser(description="Train the adapted GATv2-inspired model on grouped five-fold training data.")
    ap.add_argument("--config", default=None); ap.add_argument("--prepared-dir", default=None)
    ap.add_argument("--output-dir", default=None); ap.add_argument("--epochs", type=int)
    ap.add_argument("--max-rows", type=int); ap.add_argument("--device", choices=("auto", "cpu", "cuda"))
    ap.add_argument("--fold", type=int, help="Run one outer fold only (for a controlled pilot); default runs all configured folds")
    ap.add_argument("--refit-on-outer-train", action="store_true",
                    help="After inner selection, refit a fresh model on all outer-training rows for the selected epoch count")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args(); cfg = config(args.config)
    prepared = baseline_path(args.prepared_dir or cfg["data"]["prepared_dir"])
    out = baseline_path(args.output_dir or cfg["data"]["output_dir"])
    meta, arrays = load_prepared(prepared)
    n = len(arrays["pairs"]); row_ids = np.arange(n)
    limit = args.max_rows if args.max_rows is not None else cfg["training"].get("max_rows")
    if limit is not None:
        if limit < 10: raise ValueError("--max-rows must be at least 10")
        row_ids = row_ids[:min(limit, n)]
    tc = cfg["training"]; mc = cfg["model"]
    seed, folds = int(tc["seed"]), int(tc["folds"])
    if args.fold is not None and not 0 <= args.fold < folds:
        raise ValueError(f"--fold must be in [0, {folds - 1}]")
    if args.refit_on_outer_train and args.resume:
        raise ValueError("Resume with --refit-on-outer-train is not supported; use a fresh output directory")
    selected_folds = [args.fold] if args.fold is not None else list(range(folds))
    pair_smiles = arrays["smiles"][arrays["pairs"]]
    assignments = np.asarray([pair_fold(a, b, seed, folds) for a, b in pair_smiles])
    if len(set(assignments[row_ids])) < 2:
        raise ValueError("Selected rows do not populate at least two grouped folds")
    requested = args.device or tc["device"]
    if requested == "cuda" and not torch.cuda.is_available(): raise RuntimeError("CUDA was requested but is unavailable")
    device = torch.device("cuda" if requested == "auto" and torch.cuda.is_available() else ("cpu" if requested == "auto" else requested))
    if out.exists() and any(out.iterdir()):
        if not args.resume: raise FileExistsError(f"Output directory is non-empty: {out}; choose another path or pass --resume")
    out.mkdir(parents=True, exist_ok=True)
    run_meta_path = out / "run_manifest.json"
    run_identity = {"seed": seed, "folds": folds, "selected_folds": selected_folds, "configuration": cfg,
                    "dataset_sha256": meta["source_sha256"], "row_count": n,
                    "cli_overrides": {"epochs": args.epochs, "max_rows": limit, "device": args.device, "fold": args.fold,
                                      "refit_on_outer_train": args.refit_on_outer_train}}
    if args.resume:
        if not run_meta_path.exists():
            raise ValueError("Cannot safely resume: run_manifest.json is missing")
        old_manifest = json.loads(run_meta_path.read_text(encoding="utf-8"))
        if old_manifest.get("run_identity") != run_identity:
            raise ValueError("Cannot resume: configuration or prepared dataset differs from the original run")
    else:
        run_meta_path.write_text(json.dumps({"status": "running", "run_identity": run_identity,
            "created_utc": datetime.now(timezone.utc).isoformat(), "fold_results": []}, indent=2), encoding="utf-8")
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    folds_meta = []
    outer_train_sizes = {}
    for fold in selected_folds:
        val = row_ids[assignments[row_ids] == fold]
        outer_train = row_ids[assignments[row_ids] != fold]
        if len(val) == 0 or len(outer_train) == 0:
            raise ValueError(f"Outer fold {fold} has an empty partition")
        train, stop = grouped_inner_split(outer_train, pair_smiles, seed, fold)
        outer_train_sizes[fold] = len(outer_train)
        fold_dir = out / f"fold_{fold}"; fold_dir.mkdir(exist_ok=True)
        checkpoint = fold_dir / "latest.pt"; best_path = fold_dir / "best.pt"
        train_nodes = np.unique(arrays["pairs"][train])
        scaler = StandardScaler().fit(arrays["descriptors"][train_nodes])
        desc = scaler.transform(arrays["descriptors"]).astype(np.float32)
        feat = [torch.as_tensor(arrays[k], dtype=torch.float32, device=device) for k in ("morgan", "maccs")]
        feat.append(torch.as_tensor(desc, dtype=torch.float32, device=device))
        train_pairs = arrays["pairs"][train]
        # The graph is built only from training-fold input pairs; no target is read here.
        edges = training_graph_edges(train_pairs, len(arrays["smiles"]))
        edge_index = torch.as_tensor(edges.T, dtype=torch.long, device=device)
        torch.manual_seed(seed)
        if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
        model = FeatureAttentiveGATv2(feat[0].shape[1], feat[1].shape[1], feat[2].shape[1],
                 len(meta["severity_labels"]), len(meta["binary_columns"]), len(meta["prr_columns"]),
                 int(mc["hidden_dim"]), int(mc["attention_heads"]), int(mc["gat_layers"]), float(mc["dropout"])).to(device)
        initial_parameters = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
        optimizer = torch.optim.AdamW(model.parameters(), lr=float(tc["learning_rate"]), weight_decay=float(tc["weight_decay"]))
        if device.type == "cuda": torch.cuda.reset_peak_memory_stats(device)
        ysev = torch.as_tensor(arrays["y_severity"], dtype=torch.long, device=device)
        ybin = torch.as_tensor(arrays["y_binary"], dtype=torch.float32, device=device)
        yprr_raw = torch.as_tensor(arrays["y_prr"], dtype=torch.float32, device=device)
        task_stats = fit_task_statistics(arrays["y_severity"][train], arrays["y_binary"][train],
                                         arrays["y_prr"][train], classes=len(meta["severity_labels"]))
        class_weights = torch.as_tensor(task_stats["severity_class_weights"], dtype=torch.float32, device=device)
        binary_pos_weight = torch.as_tensor(task_stats["binary_pos_weight"], dtype=torch.float32, device=device)
        prr_mean = torch.as_tensor(task_stats["prr_mean"], dtype=torch.float32, device=device)
        prr_scale = torch.as_tensor(task_stats["prr_scale"], dtype=torch.float32, device=device)
        # PRR is non-negative. Fit and optimize a standardized log1p target;
        # only observed positive entries enter the masked regression loss.
        yprr = (torch.log1p(yprr_raw) - prr_mean) / prr_scale
        tr = torch.as_tensor(train, dtype=torch.long, device=device); st = torch.as_tensor(stop, dtype=torch.long, device=device)
        selection_metric = str(tc.get("selection_metric", "inner_total_loss"))
        if selection_metric not in {"inner_total_loss", "severity_macro_f1"}:
            raise ValueError("training.selection_metric must be inner_total_loss or severity_macro_f1")
        min_delta = float(tc.get("early_stopping_min_delta", 0.0))
        best = -float("inf") if selection_metric == "severity_macro_f1" else float("inf")
        early_stop_best = best
        best_val_loss, stale, start = float("inf"), 0, 0
        if args.resume and checkpoint.exists():
            saved = torch.load(checkpoint, map_location=device, weights_only=False)
            model.load_state_dict(saved["model"]); optimizer.load_state_dict(saved["optimizer"]); start = saved["epoch"] + 1
            best, stale = saved.get("best_metric", saved["best_loss"]), saved["stale"]
            early_stop_best = float(saved.get("early_stop_best", best))
            best_val_loss = float(saved.get("best_val_loss", saved["best_loss"]))
        started = time.time(); max_epochs = args.epochs or int(tc["epochs"]); patience = int(tc["patience"])
        for epoch in range(start, max_epochs):
            model.train(); optimizer.zero_grad(set_to_none=True)
            pred = model(feat, edge_index, torch.as_tensor(arrays["pairs"][train], dtype=torch.long, device=device))
            loss_s = torch.nn.functional.cross_entropy(pred["severity"], ysev[tr], weight=class_weights)
            loss_b = torch.nn.functional.binary_cross_entropy_with_logits(pred["binary"], ybin[tr], pos_weight=binary_pos_weight)
            mask = yprr_raw[tr] > 0
            loss_r = ((pred["prr"] - yprr[tr]).square()[mask].mean() if mask.any() else pred["prr"].sum() * 0.0)
            loss = loss_s + loss_b + loss_r
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite training loss in fold {fold}, epoch {epoch + 1}")
            loss.backward(); grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step()
            model.eval()
            with torch.no_grad():
                pv = model(feat, edge_index, torch.as_tensor(arrays["pairs"][stop], dtype=torch.long, device=device))
                vl_s = torch.nn.functional.cross_entropy(pv["severity"], ysev[st], weight=class_weights)
                vl_b = torch.nn.functional.binary_cross_entropy_with_logits(pv["binary"], ybin[st], pos_weight=binary_pos_weight)
                vm = yprr_raw[st] > 0
                vl_r = ((pv["prr"] - yprr[st]).square()[vm].mean() if vm.any() else pv["prr"].sum() * 0.0)
                val_loss = float((vl_s + vl_b + vl_r).item())
                val_severity_macro_f1 = float(f1_score(ysev[st].cpu().numpy(), pv["severity"].argmax(1).cpu().numpy(),
                    labels=np.arange(len(meta["severity_labels"])), average="macro", zero_division=0))
            if not np.isfinite(val_loss):
                raise FloatingPointError(f"Non-finite inner validation loss in fold {fold}, epoch {epoch + 1}")
            metric_value = val_severity_macro_f1 if selection_metric == "severity_macro_f1" else val_loss
            improved = metric_value > best if selection_metric == "severity_macro_f1" else metric_value < best
            meaningful = metric_value > early_stop_best + min_delta if selection_metric == "severity_macro_f1" else metric_value < early_stop_best - min_delta
            if improved:
                best, best_val_loss = metric_value, val_loss
                state = {"epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                         "best_loss": val_loss, "best_val_loss": val_loss, "best_metric": best, "stale": 0,
                         "selection_metric": selection_metric}
                torch.save(state, best_path)
            if meaningful:
                early_stop_best, stale = metric_value, 0
            else:
                stale += 1
            state = {"epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                     "best_loss": best_val_loss, "best_val_loss": best_val_loss, "best_metric": best,
                     "early_stop_best": early_stop_best, "stale": stale, "selection_metric": selection_metric}
            torch.save(state, checkpoint)
            if device.type == "cuda":
                memory = torch.cuda.max_memory_allocated(device)
            else: memory = 0
            print(json.dumps({"fold": fold, "epoch": epoch + 1, "train_loss": float(loss.item()),
                "train_components": {"severity_weighted_ce": float(loss_s.item()), "binary_weighted_bce": float(loss_b.item()), "prr_standardized_mse": float(loss_r.item())},
                "inner_early_stop_loss": val_loss,
                "inner_severity_macro_f1": val_severity_macro_f1,
                "selection_metric": selection_metric, "selection_value": float(metric_value),
                "inner_validation_components": {"severity_weighted_ce": float(vl_s.item()), "binary_weighted_bce": float(vl_b.item()), "prr_standardized_mse": float(vl_r.item())},
                "gradient_norm_before_clip": float(grad_norm.item()), "cuda_peak_allocated_bytes": memory}), flush=True)
            if stale >= patience: break
        saved = torch.load(best_path, map_location=device, weights_only=False)
        selected_epoch = int(saved["epoch"] + 1)
        selection_best_path = fold_dir / "selection_best.pt"
        if args.refit_on_outer_train:
            shutil.copy2(best_path, selection_best_path)
            (fold_dir / "selection_scaler.json").write_text(
                json.dumps({"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist()}), encoding="utf-8")
            (fold_dir / "selection_task_statistics.json").write_text(
                json.dumps({k: v.tolist() for k, v in task_stats.items()}, indent=2), encoding="utf-8")

            # Refit after selection on every outer-training row. All fitted
            # transforms and graph edges are recomputed without outer rows.
            train_nodes = np.unique(arrays["pairs"][outer_train])
            scaler = StandardScaler().fit(arrays["descriptors"][train_nodes])
            desc = scaler.transform(arrays["descriptors"]).astype(np.float32)
            feat = [torch.as_tensor(arrays[k], dtype=torch.float32, device=device) for k in ("morgan", "maccs")]
            feat.append(torch.as_tensor(desc, dtype=torch.float32, device=device))
            edges = training_graph_edges(arrays["pairs"][outer_train], len(arrays["smiles"]))
            edge_index = torch.as_tensor(edges.T, dtype=torch.long, device=device)
            task_stats = fit_task_statistics(arrays["y_severity"][outer_train], arrays["y_binary"][outer_train],
                                             arrays["y_prr"][outer_train], classes=len(meta["severity_labels"]))
            class_weights = torch.as_tensor(task_stats["severity_class_weights"], dtype=torch.float32, device=device)
            binary_pos_weight = torch.as_tensor(task_stats["binary_pos_weight"], dtype=torch.float32, device=device)
            prr_mean = torch.as_tensor(task_stats["prr_mean"], dtype=torch.float32, device=device)
            prr_scale = torch.as_tensor(task_stats["prr_scale"], dtype=torch.float32, device=device)
            yprr = (torch.log1p(yprr_raw) - prr_mean) / prr_scale
            outer_train_tensor = torch.as_tensor(outer_train, dtype=torch.long, device=device)
            torch.manual_seed(seed)
            if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
            model = FeatureAttentiveGATv2(feat[0].shape[1], feat[1].shape[1], feat[2].shape[1],
                     len(meta["severity_labels"]), len(meta["binary_columns"]), len(meta["prr_columns"]),
                     int(mc["hidden_dim"]), int(mc["attention_heads"]), int(mc["gat_layers"]), float(mc["dropout"])).to(device)
            initial_parameters = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
            optimizer = torch.optim.AdamW(model.parameters(), lr=float(tc["learning_rate"]), weight_decay=float(tc["weight_decay"]))
            refit_started = time.time()
            for refit_epoch in range(selected_epoch):
                model.train(); optimizer.zero_grad(set_to_none=True)
                rp = model(feat, edge_index, torch.as_tensor(arrays["pairs"][outer_train], dtype=torch.long, device=device))
                rs = torch.nn.functional.cross_entropy(rp["severity"], ysev[outer_train_tensor], weight=class_weights)
                rb = torch.nn.functional.binary_cross_entropy_with_logits(rp["binary"], ybin[outer_train_tensor], pos_weight=binary_pos_weight)
                rm = yprr_raw[outer_train_tensor] > 0
                rr = ((rp["prr"] - yprr[outer_train_tensor]).square()[rm].mean() if rm.any() else rp["prr"].sum() * 0.0)
                total = rs + rb + rr
                if not torch.isfinite(total):
                    raise FloatingPointError(f"Non-finite outer-refit loss in fold {fold}, epoch {refit_epoch + 1}")
                total.backward(); refit_grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step()
                model.eval()
                state = {"epoch": refit_epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                         "best_loss": float(total.item()), "best_metric": float(saved.get("best_metric", best)),
                         "stale": 0, "training_mode": "outer_train_refit", "selection_epoch": selected_epoch}
                torch.save(state, checkpoint); torch.save(state, best_path)
                print(json.dumps({"fold": fold, "phase": "outer_train_refit", "epoch": refit_epoch + 1,
                    "selected_epoch": selected_epoch, "train_loss": float(total.item()),
                    "train_components": {"severity_weighted_ce": float(rs.item()), "binary_weighted_bce": float(rb.item()), "prr_standardized_mse": float(rr.item())},
                    "gradient_norm_before_clip": float(refit_grad_norm.item())}), flush=True)
            saved = torch.load(best_path, map_location=device, weights_only=False)
            update_l2 = float(torch.sqrt(sum((parameter.detach() - initial_parameters[name]).square().sum()
                                             for name, parameter in model.named_parameters())).item())
            refit_seconds = time.time() - refit_started
        else:
            model.load_state_dict(saved["model"])
            update_l2 = float(torch.sqrt(sum((parameter.detach() - initial_parameters[name]).square().sum()
                                             for name, parameter in model.named_parameters())).item())
            refit_seconds = 0.0
        model.eval()
        with torch.no_grad():
            p = model(feat, edge_index, torch.as_tensor(arrays["pairs"][val], dtype=torch.long, device=device))
        np.savez_compressed(fold_dir / "validation_predictions.npz", row_index=val,
             severity_prob=torch.softmax(p["severity"], 1).cpu().numpy(), binary_prob=torch.sigmoid(p["binary"]).cpu().numpy(),
             prr_pred=torch.expm1(p["prr"] * prr_scale + prr_mean).clamp_min(0).cpu().numpy())
        folds_meta.append({"fold": fold, "fit_rows": len(train), "early_stop_rows": len(stop), "outer_train_rows": len(outer_train), "validation_rows": len(val), "selected_epoch": selected_epoch, "selection_metric": selection_metric, "best_selection_value": float(best), "training_seconds": time.time() - started, "refit_seconds": refit_seconds, "best_inner_validation_loss": best_val_loss, "parameter_update_l2_from_initialization": update_l2, "cuda_peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0})
        (fold_dir / "scaler.json").write_text(json.dumps({"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist()}), encoding="utf-8")
        (fold_dir / "task_statistics.json").write_text(json.dumps({k: v.tolist() for k, v in task_stats.items()}, indent=2), encoding="utf-8")
        current = {"status": "running", "run_identity": run_identity, "fold_results": folds_meta}
        run_meta_path.write_text(json.dumps(current, indent=2), encoding="utf-8")
    try:
        revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        revision = None
    runtime = {"python": platform.python_version(), "pytorch": torch.__version__, "cuda_available": torch.cuda.is_available(), "device": str(device)}
    if device.type == "cuda": runtime["gpu_name"] = torch.cuda.get_device_name(device)
    manifest = {"status": "completed_selected_folds", "adaptation": True, "created_utc": datetime.now(timezone.utc).isoformat(), "seed": seed, "folds": folds, "selected_folds": selected_folds, "device": str(device), "git_commit": revision, "configuration": cfg, "effective_training": {"batching": "full fold graph and pair rows", "mixed_precision": False, "optimizer": "AdamW", "gradient_clip_norm": 1.0, "selection_metric": selection_metric, "outer_train_refit": args.refit_on_outer_train, "task_balancing": "fit-only inverse-frequency severity and binary-positive weights; fit-only positive log1p(PRR) standardization; equal summed task losses"}, "run_identity": run_identity, "runtime": runtime, "dataset": meta, "fold_results": folds_meta, "validation": "ddi-pair-fold-v1; unordered raw-SMILES pairs; target-blind", "early_stopping": "target-blind pair-grouped inner split drawn from each outer training partition; outer fold used only for final predictions", "reproducibility_note": "Fixed seeds and target-blind deterministic folds; GPU scatter reductions may prevent bitwise-identical CUDA runs."}
    run_meta_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Completed selected folds {selected_folds}. Results: {out}")
    return 0


if __name__ == "__main__": raise SystemExit(main())
