"""Train fingerprint logistic and MLP baselines on the benchmark's fixed folds.

All outputs are written to a new run directory. Outer validation rows are never
used for fitting transforms, class weights, early stopping, or model selection.
"""
from __future__ import annotations

import argparse
import json
import hashlib
import logging
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "research_baselines/final_comparison"
sys_path = ROOT / "research_baselines/feature_attentive_gatv2/scripts"
import sys
sys.path.insert(0, str(sys_path))
from common import pair_fold, grouped_inner_split, load_prepared  # noqa: E402


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def design(arrays, rows: np.ndarray, drug_scaler: StandardScaler | None = None) -> np.ndarray:
    pair = arrays["pairs"][rows]
    pieces = []
    for key in ("morgan", "maccs", "descriptors"):
        x = arrays[key]
        if key == "descriptors" and drug_scaler is not None:
            x = drug_scaler.transform(x).astype(np.float32)
        a, b = x[pair[:, 0]], x[pair[:, 1]]
        pieces.append(np.concatenate((a + b, np.abs(a - b), a * b), axis=1))
    return np.concatenate(pieces, axis=1).astype(np.float32)


class PairMLP(nn.Module):
    def __init__(self, input_dim: int, n_classes: int, n_binary: int, n_prr: int):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(input_dim, 384), nn.GELU(), nn.LayerNorm(384),
                                   nn.Dropout(.25), nn.Linear(384, 192), nn.GELU(),
                                   nn.LayerNorm(192), nn.Dropout(.15))
        self.severity = nn.Linear(192, n_classes)
        self.binary = nn.Linear(192, n_binary)
        self.prr = nn.Linear(192, n_prr)

    def forward(self, x):
        h = self.trunk(x)
        return self.severity(h), self.binary(h), self.prr(h)


class PairLinear(nn.Module):
    """Linear multinomial/binary logistic and masked regression heads."""
    def __init__(self, input_dim: int, n_classes: int, n_binary: int, n_prr: int):
        super().__init__()
        self.severity = nn.Linear(input_dim, n_classes)
        self.binary = nn.Linear(input_dim, n_binary)
        self.prr = nn.Linear(input_dim, n_prr)
    def forward(self, x):
        return self.severity(x), self.binary(x), self.prr(x)


def train_epoch(model, optimizer, x, ys, yb, yr, mask, cw, pw, rm, rs, batch_size, device):
    model.train()
    order = torch.randperm(len(x), device=device)
    sums = np.zeros(4, dtype=np.float64)
    for idx in order.split(batch_size):
        xs = x[idx]
        ps, pb, pr = model(xs)
        sev = F.cross_entropy(ps, ys[idx], weight=cw)
        binary = F.binary_cross_entropy_with_logits(pb, yb[idx], pos_weight=pw)
        target = torch.where(mask[idx], (torch.log1p(yr[idx].clamp_min(0)) - rm) / rs, torch.zeros_like(pr))
        reg = F.smooth_l1_loss(pr[mask[idx]], target[mask[idx]]) if mask[idx].any() else pr.sum() * 0
        loss = sev + binary + reg
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        sums += np.asarray([loss.item(), sev.item(), binary.item(), reg.item()]) * len(idx)
    return (sums / len(x)).tolist()


@torch.no_grad()
def predict(model, x, batch_size, device, rm, rs):
    model.eval()
    outputs = [[], [], []]
    for xs in x.split(batch_size):
        a, b, c = model(xs.to(device))
        outputs[0].append(torch.softmax(a, 1).cpu().numpy())
        outputs[1].append(torch.sigmoid(b).cpu().numpy())
        outputs[2].append((torch.expm1(c * rs + rm)).clamp_min(0).cpu().numpy())
    return [np.concatenate(x, axis=0) for x in outputs]


def fit_mlp_fold(arrays, folds, pair_smiles, ys, yb, yr, fold, seed, run_dir, device,
                 epochs=40, patience=6, batch_size=128, model_class=PairMLP, tag="fingerprint_mlp"):
    outer = np.flatnonzero(folds != fold)
    valid = np.flatnonzero(folds == fold)
    inner_fit, inner_stop = grouped_inner_split(outer, pair_smiles, seed, fold, 5)
    n_classes, nb, nr = int(ys.max() + 1), yb.shape[1], yr.shape[1]
    device = torch.device(device)
    model_seed = seed + fold * 100 + (1 if tag == "fingerprint_logistic" else 2)
    np.random.seed(model_seed)
    torch.manual_seed(model_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(model_seed)
        torch.cuda.reset_peak_memory_stats(device)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    artifact_dir = run_dir / f"fold_{fold}" / tag
    artifact_dir.mkdir(parents=True, exist_ok=True)

    def fit_scaler(rows):
        return StandardScaler().fit(arrays["descriptors"][np.unique(arrays["pairs"][rows])])

    # Inner validation for early stopping. Transform statistics use inner-fit drugs only.
    scaler = fit_scaler(inner_fit)
    xi, xv = design(arrays, inner_fit, scaler), design(arrays, inner_stop, scaler)
    mean = np.zeros(nr, dtype=np.float32); scale = np.ones(nr, dtype=np.float32)
    for j in range(nr):
        v = np.log1p(yr[inner_fit[yr[inner_fit, j] > 0], j])
        if len(v):
            mean[j], scale[j] = v.mean(), max(v.std(), 1e-6)
    pos = yb[inner_fit].sum(0).astype(np.float32)
    pos_weight = np.clip((len(inner_fit) - pos) / np.maximum(pos, 1), 1, 30)
    counts = np.bincount(ys[inner_fit], minlength=n_classes)
    class_weight = len(inner_fit) / np.maximum(counts, 1) / n_classes
    tensors = lambda x, dtype: torch.as_tensor(x, dtype=dtype, device=device)
    xi_t = tensors(xi, torch.float32); xv_t = tensors(xv, torch.float32)
    ys_t = tensors(ys[inner_fit], torch.long); yb_t = tensors(yb[inner_fit], torch.float32)
    yr_t = tensors(yr[inner_fit], torch.float32); mask_t = tensors(yr[inner_fit] > 0, torch.bool)
    cw_t = tensors(class_weight, torch.float32); pw_t = tensors(pos_weight, torch.float32)
    rm_t = tensors(mean, torch.float32); rs_t = tensors(scale, torch.float32)
    model = model_class(xi.shape[1], n_classes, nb, nr).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=7e-4, weight_decay=1e-4)
    best, selected, stale = float("inf"), 1, 0
    best_state = None
    histories = []
    for epoch in range(1, epochs + 1):
        tr = train_epoch(model, optimizer, xi_t, ys_t, yb_t, yr_t, mask_t, cw_t, pw_t,
                         rm_t, rs_t, batch_size, device)
        model.eval()
        with torch.no_grad():
            ps, pb, pr = model(xv_t)
            # Selection score uses inner validation only, with fixed task losses.
            sev_v = F.cross_entropy(ps, tensors(ys[inner_stop], torch.long))
            bin_v = F.binary_cross_entropy_with_logits(pb, tensors(yb[inner_stop], torch.float32))
            valid_mask = yr[inner_stop] > 0
            log_target = (np.log1p(yr[inner_stop]) - mean) / scale
            if valid_mask.any():
                reg_v = F.smooth_l1_loss(pr[tensors(valid_mask, torch.bool)], tensors(log_target, torch.float32)[tensors(valid_mask, torch.bool)])
            else: reg_v = pr.sum() * 0
            score = float((sev_v + bin_v + reg_v).item())
        histories.append({"epoch": epoch, "train_total": tr[0], "train_severity": tr[1],
                          "train_binary": tr[2], "train_prr": tr[3], "inner_validation_total": score})
        if score < best - 1e-5:
            best, selected, stale = score, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= patience: break
    if best_state is None: raise RuntimeError("MLP early stopping did not select a checkpoint")
    torch.save({"state_dict": best_state, "selected_epoch": selected, "input_dim": xi.shape[1]}, artifact_dir / "inner_best.pt")

    # Refit on every outer-training row for the selected epoch count.
    scaler = fit_scaler(outer)
    xtr, xval = design(arrays, outer, scaler), design(arrays, valid, scaler)
    mean = np.zeros(nr, dtype=np.float32); scale = np.ones(nr, dtype=np.float32)
    for j in range(nr):
        v = np.log1p(yr[outer[yr[outer, j] > 0], j])
        if len(v): mean[j], scale[j] = v.mean(), max(v.std(), 1e-6)
    pos = yb[outer].sum(0).astype(np.float32)
    pos_weight = np.clip((len(outer) - pos) / np.maximum(pos, 1), 1, 30)
    counts = np.bincount(ys[outer], minlength=n_classes)
    class_weight = len(outer) / np.maximum(counts, 1) / n_classes
    model = model_class(xtr.shape[1], n_classes, nb, nr).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=7e-4, weight_decay=1e-4)
    tensors = lambda x, dtype: torch.as_tensor(x, dtype=dtype, device=device)
    train_epoch(model, optimizer, tensors(xtr, torch.float32), tensors(ys[outer], torch.long),
                tensors(yb[outer], torch.float32), tensors(yr[outer], torch.float32),
                tensors(yr[outer] > 0, torch.bool), tensors(class_weight, torch.float32),
                tensors(pos_weight, torch.float32), tensors(mean, torch.float32), tensors(scale, torch.float32),
                batch_size, device)
    # Repeat exactly selected epochs: train_epoch above is one epoch.
    for _ in range(1, selected):
        train_epoch(model, optimizer, tensors(xtr, torch.float32), tensors(ys[outer], torch.long),
                    tensors(yb[outer], torch.float32), tensors(yr[outer], torch.float32),
                    tensors(yr[outer] > 0, torch.bool), tensors(class_weight, torch.float32),
                    tensors(pos_weight, torch.float32), tensors(mean, torch.float32), tensors(scale, torch.float32),
                    batch_size, device)
    torch.save({"state_dict": model.state_dict(), "selected_epoch": selected, "input_dim": xtr.shape[1],
                "descriptor_scaler": scaler, "prr_mean": mean, "prr_scale": scale},
               artifact_dir / "checkpoint.pt")
    probs, binary, prr = predict(model, tensors(xval, torch.float32), batch_size, device,
                                 tensors(mean, torch.float32), tensors(scale, torch.float32))
    peak_memory = int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None
    return probs, binary, prr, {"selected_epoch": selected, "best_inner_loss": best, "epochs_ran": len(histories),
                                "random_seed": model_seed, "peak_cuda_memory_bytes": peak_memory,
                                "history": histories}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train-csv", type=Path, default=ROOT / "data/raw/train.csv")
    p.add_argument("--prepared-dir", type=Path, default=ROOT / "research_baselines/feature_attentive_gatv2/data/processed")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    p.add_argument("--mlp-epochs", type=int, default=40)
    args = p.parse_args()
    out = args.output_dir.resolve()
    if out.exists(): raise FileExistsError(f"Refusing to overwrite {out}")
    csv = args.train_csv.resolve(); frame = pd.read_csv(csv); meta, arrays = load_prepared(args.prepared_dir.resolve())
    if meta.get("source_sha256") != sha256(csv): raise ValueError("Prepared features do not match dataset SHA")
    pair_smiles = arrays["smiles"][arrays["pairs"]]
    if not np.array_equal(pair_smiles, frame[["SMILES_A", "SMILES_B"]].astype(str).to_numpy()): raise ValueError("Feature rows are misaligned")
    class_names = list(meta["severity_labels"]); class_to_id = {v:i for i,v in enumerate(class_names)}
    ys = np.asarray([class_to_id[x] for x in frame["Severity"]], dtype=np.int64)
    bc, rc = list(meta["binary_columns"]), list(meta["prr_columns"])
    yb = frame[bc].to_numpy(dtype=np.int8); yr = np.nan_to_num(frame[rc].to_numpy(dtype=np.float32), nan=0, posinf=0, neginf=0)
    folds = np.asarray([pair_fold(a,b,args.seed,5) for a,b in pair_smiles], dtype=np.int8)
    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device)
    if device == "cuda" and not torch.cuda.is_available(): raise RuntimeError("CUDA requested but unavailable")
    out.mkdir(parents=True)
    manifest = {"status":"running", "created_utc":datetime.now(timezone.utc).isoformat(), "dataset_sha256":sha256(csv),
                "run_id":out.name,"rows":len(frame), "seed":args.seed, "outer_split":"ddi-pair-fold-v1, seed 42, unordered raw-SMILES pair",
                "models":{"fingerprint_logistic":{"estimator":"linear multinomial logistic severity head plus 50 independent logistic binary heads","optimizer":"AdamW(lr=0.0007, wd=0.0001)","early_stopping":"inner grouped stop split; validation total loss; patience=6","refit":"outer-train for selected epoch count"},
                          "fingerprint_mlp":{"hidden":[384,192],"dropout":[.25,.15],"optimizer":"AdamW(lr=0.0007, wd=0.0001)","early_stopping":"inner grouped stop split; validation total loss; patience=6","refit":"outer-train for selected epoch count"}},
                "features":"Morgan+MACCS+physchem symmetric pair blocks [a+b, abs(a-b), a*b]", "device":device,
                "runtime":{"python":platform.python_version(),"pytorch":str(torch.__version__),"sklearn":sklearn.__version__,"gpu":torch.cuda.get_device_name(0) if device=="cuda" else None},"folds":[]}
    (out/"run_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    config_snapshot = {"seed":args.seed,"outer_folds":5,"outer_split":manifest["outer_split"],
        "features":{"morgan":2048,"maccs":167,"physicochemical_descriptors":11,
                     "pair_encoding":"concatenate a+b, absolute difference, elementwise product","pair_dimension":6678,
                     "descriptor_scaler_fit_scope":"unique drugs in current training subset"},
        "targets":{"severity_class_order":class_names,"binary_columns":bc,"binary_threshold":0.5,
                    "prr_columns":rc,"prr_mask":"finite positive observed values only; zero/missing excluded"},
        "optimizer":{"name":"AdamW","learning_rate":0.0007,"weight_decay":0.0001,"batch_size":128,
                      "max_epochs":args.mlp_epochs,"early_stopping_patience":6,"early_stopping_min_delta":0.00001,
                      "gradient_clip_norm":1.0,"selection":"inner grouped validation total loss","refit":"outer training for selected epoch count"},
        "fingerprint_logistic":{"architecture":"linear affine multinomial severity head, 50 binary logistic heads, and 50 PRR linear outputs"},
        "fingerprint_mlp":{"hidden_dimensions":[384,192],"activation":"GELU","dropout":[0.25,0.15],"normalization":"LayerNorm"},
        "losses":{"severity":"training-subset inverse-frequency weighted cross entropy","binary":"BCE with per-target negative/positive training ratio clipped to 1..30","prr":"masked Smooth L1 over training-positive cells after per-target log1p standardization"},
        "determinism":"model seed = seed + fold*100 + model offset (1 linear, 2 MLP); NumPy, Torch, CUDA seeds set; cuDNN deterministic enabled",
        "environment":manifest["runtime"],"device":device}
    (out/"config_snapshot.json").write_text(json.dumps(config_snapshot,indent=2),encoding="utf-8")
    n=len(frame); nclass=len(class_names); nb=len(bc); nr=len(rc)
    outputs={name:{"severity":np.full((n,nclass),np.nan,np.float32),"binary":np.full((n,nb),np.nan,np.float32),"prr":np.full((n,nr),np.nan,np.float32)} for name in ("fingerprint_logistic","fingerprint_mlp")}
    log_path=out/"training.log"
    logging.basicConfig(level=logging.INFO, handlers=[logging.FileHandler(log_path,encoding="utf-8"),logging.StreamHandler()],format="%(asctime)s %(message)s")
    for fold in range(5):
        start=time.perf_counter(); rows=np.flatnonzero(folds==fold); train=np.flatnonzero(folds!=fold)
        (out/f"fold_{fold}").mkdir()
        fold_meta={"fold":fold,"train_rows":len(train),"validation_rows":len(rows)}
        for model_name,model_class in (("fingerprint_logistic",PairLinear),("fingerprint_mlp",PairMLP)):
            model_start=time.perf_counter()
            sp,bp,rp,selection=fit_mlp_fold(arrays,folds,pair_smiles,ys,yb,yr,fold,args.seed,out,device,
                                             epochs=args.mlp_epochs,model_class=model_class,tag=model_name)
            outputs[model_name]["severity"][rows]=sp; outputs[model_name]["binary"][rows]=bp; outputs[model_name]["prr"][rows]=rp
            selection["duration_seconds"]=time.perf_counter()-model_start
            (out/f"fold_{fold}"/f"{model_name}_selection.json").write_text(json.dumps(selection,indent=2),encoding="utf-8")
            fold_meta[f"{model_name}_selected_epoch"]=selection["selected_epoch"]
            fold_meta[f"{model_name}_duration_seconds"]=selection["duration_seconds"]
        fold_meta["duration_seconds"]=time.perf_counter()-start
        manifest["folds"].append(fold_meta); (out/"run_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
        logging.info("%s",json.dumps(fold_meta))
    for model_name,z in outputs.items():
        if any(not np.isfinite(x).all() for x in z.values()): raise FloatingPointError(f"Incomplete OOF predictions: {model_name}")
        np.savez_compressed(out/f"{model_name}_oof.npz",row_index=np.arange(n),fold=folds,severity_prob=z["severity"],binary_prob=z["binary"],prr_pred=z["prr"])
    manifest["status"]="completed"; manifest["total_seconds"]=sum(x["duration_seconds"] for x in manifest["folds"])
    (out/"run_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    logging.info("Completed run %s",out)

if __name__=="__main__": main()
