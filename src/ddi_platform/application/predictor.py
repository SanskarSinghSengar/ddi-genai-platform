"""Singleton-ready inference wrapper for the final full-data checkpoint."""

from __future__ import annotations

import hashlib
import json
import pickle
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ddi_platform.device import resolve_device
from ddi_platform.molecular.batching import batch_graphs
from ddi_platform.molecular.graph import smiles_to_graph
from ddi_platform.training.multitask import MultiTaskDDIModel
from ddi_platform.training.multitask_data import CLASS_NAMES
from ddi_platform.training.pharmacology_data import PharmacologyDataAdapter


class DDIModelService:
    def __init__(self, checkpoint_path: str | Path, adapter_path: str | Path,
                 train_csv: str | Path, device: str = "auto",
                 configuration_path: str | Path | None = None,
                 preprocessing_metadata_path: str | Path | None = None,
                 oof_metrics_path: str | Path | None = None) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.train_csv = Path(train_csv)
        self.configuration = json.loads(Path(configuration_path or self.checkpoint_path.with_name("configuration.json")).read_text(encoding="utf-8"))
        preprocessing = json.loads(Path(preprocessing_metadata_path or self.checkpoint_path.with_name("preprocessing_metadata.json")).read_text(encoding="utf-8"))
        if preprocessing.get("method", "").casefold() != "truncatedsvd" or preprocessing.get("fit_scope") != "all labeled training rows only":
            raise ValueError("Expected the final full-data TruncatedSVD preprocessing metadata")
        if preprocessing.get("config") != self.configuration.get("preprocessing"):
            raise ValueError("Configuration and preprocessing metadata are inconsistent")
        checkpoint = torch.load(self.checkpoint_path, map_location="cpu", weights_only=True)
        self.metadata = checkpoint.get("metadata", {})
        if self.metadata.get("training_mode") != "full_train":
            raise ValueError("Application requires the final full-data checkpoint, not a fold checkpoint")
        if int(self.metadata.get("training_rows", 0)) != 15284 or int(self.metadata.get("validation_rows", -1)) != 0:
            raise ValueError("Checkpoint metadata does not describe the expected full-data training run")
        checkpoint_config = checkpoint.get("configuration", {})
        if checkpoint_config != self.configuration.get("configuration"):
            raise ValueError("Checkpoint training configuration does not match configuration.json")
        self.binary_columns = list(self.metadata.get("binary_target_columns", []))
        self.prr_columns = list(self.metadata.get("prr_target_columns", []))
        if len(self.binary_columns) != 50 or len(self.prr_columns) != 50:
            raise ValueError("Final checkpoint must contain 50 binary and 50 PRR output targets")
        self.pharmacology_config = self.metadata.get("pharmacology_config", {})
        with Path(adapter_path).open("rb") as handle:
            self.adapter = pickle.load(handle)
        if not isinstance(self.adapter, PharmacologyDataAdapter):
            raise TypeError("Preprocessing file is not a fitted PharmacologyDataAdapter")
        if asdict(self.adapter.config) != preprocessing.get("config"):
            raise ValueError("Fitted adapter does not match saved preprocessing metadata")
        dataset_digest = hashlib.sha256(self.train_csv.read_bytes()).hexdigest()
        if dataset_digest != self.configuration.get("dataset_sha256"):
            raise ValueError("train.csv does not match the dataset used for final model training")
        if list(self.binary_columns) != self.metadata.get("binary_target_columns") or list(self.prr_columns) != self.metadata.get("prr_target_columns"):
            raise ValueError("Checkpoint target ordering metadata is invalid")
        if self.adapter.config.input_dim != int(self.pharmacology_config.get("indication_dim", 32)) + int(self.pharmacology_config.get("warning_dim", 64)) + int(self.pharmacology_config.get("cyp450_dim", 16)) + 3:
            raise ValueError("Checkpoint and preprocessing feature dimensions differ")
        self.device = resolve_device(device)
        train_config = self.configuration.get("configuration", {})
        self.amp = bool(train_config.get("amp", True) and self.device.type == "cuda")
        self.model = MultiTaskDDIModel(
            pharmacology_input_dim=self.adapter.config.input_dim,
            num_binary_targets=len(self.binary_columns), num_prr_targets=len(self.prr_columns),
        ).to(self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        self.model.eval()
        digest = hashlib.sha256(self.checkpoint_path.read_bytes()).hexdigest()
        metrics_path = Path(oof_metrics_path or self.checkpoint_path.parents[2] / "runs" / "multitask_5fold_longer_50ep_20261014" / "oof_metrics.json")
        oof_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        pooled = oof_metrics.get("pooled_oof", {})
        self.model_info = {
            "version": self.configuration.get("experiment", self.checkpoint_path.parent.name),
            "checkpoint": str(self.checkpoint_path),
            "checkpoint_sha256": digest,
            "training_rows": int(self.metadata["training_rows"]),
            "validation_metrics": None,
            "reference_oof_metrics": {
                "severity_accuracy": pooled.get("severity_accuracy"),
                "severity_macro_f1": pooled.get("severity_macro_f1"),
                "minor_recall": pooled.get("severity_recall", {}).get("Minor"),
                "binary_micro_f1": pooled.get("binary_micro_f1_at_0_5"),
                "prr_rmse": pooled.get("prr_masked_rmse"),
                "evaluation": "grouped five-fold OOF; not test accuracy",
            },
            "device": str(self.device), "amp_enabled": self.amp,
            "severity_classes": list(CLASS_NAMES),
        }

    @staticmethod
    def _model_row(profile: Any, side: str) -> dict[str, str | None]:
        row: dict[str, str | None] = {}
        for field in ("Indication", "Warning", "CYP450_Enzymes"):
            row[f"{field}_{side}"] = profile.fields.get(field)
        return row

    @staticmethod
    def _binary_probabilities(logits: torch.Tensor) -> torch.Tensor:
        """Convert the multi-label head's logits to probabilities once."""
        return torch.sigmoid(logits.float())

    def predict(self, drug_a: Any, drug_b: Any) -> dict[str, Any]:
        row_a, row_b = self._model_row(drug_a, "A"), self._model_row(drug_b, "B")
        features_a = torch.from_numpy(self.adapter.transform([row_a], "A")).to(self.device)
        features_b = torch.from_numpy(self.adapter.transform([row_b], "B")).to(self.device)
        graph_a = batch_graphs([smiles_to_graph(drug_a.smiles)]).to(self.device)
        graph_b = batch_graphs([smiles_to_graph(drug_b.smiles)]).to(self.device)
        with torch.inference_mode(), torch.autocast(device_type=self.device.type, enabled=self.amp):
            output = self.model(graph_a, features_a, graph_b, features_b)
            severity_probs = torch.softmax(output["severity_logits"].float(), dim=-1)[0].cpu().numpy()
            binary_probs = self._binary_probabilities(output["binary_logits"])[0].cpu().numpy()
            prr_values = output["prr_values"].float()[0].clamp_min(0).cpu().numpy()
        severity_index = int(severity_probs.argmax())
        severity = {
            "label": CLASS_NAMES[severity_index],
            "probability": float(severity_probs[severity_index]),
            "probabilities": {name: float(severity_probs[i]) for i, name in enumerate(CLASS_NAMES)},
            "confidence_note": "Maximum softmax score; not a calibrated clinical probability.",
        }
        # Threshold the sigmoid probabilities, never the unbounded logits.
        side_effects = [{"name": name.removeprefix("Target_Binary_"), "probability": float(prob),
                         "present": bool(prob >= 0.5)} for name, prob in zip(self.binary_columns, binary_probs, strict=True)]
        side_effects.sort(key=lambda item: item["probability"], reverse=True)
        prr = [{"name": name.removeprefix("Target_PRR_"), "value": float(value)}
               for name, value in zip(self.prr_columns, prr_values, strict=True)]
        prr.sort(key=lambda item: item["value"], reverse=True)
        return {
            "drug_a": {"drug_id": drug_a.drug_id, "smiles": drug_a.smiles},
            "drug_b": {"drug_id": drug_b.drug_id, "smiles": drug_b.smiles},
            "severity": severity,
            "side_effects": side_effects,
            "prr": prr,
            "explainability": {
                "severity_uncertainty": float(1 - severity_probs.max()),
                "description": "Model scores are computational estimates; no causal feature attribution is available.",
            },
            "model_version": self.model_info["version"],
        }
