from __future__ import annotations

import csv
import hashlib
import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ddi_platform.application.catalog import DRUG_TEXT_FIELDS, DrugCatalog, canonicalize_smiles
from ddi_platform.application.name_resolver import PubChemNameResolver
from ddi_platform.application.explanation import local_summary, validate_citations
from ddi_platform.application.rag import EvidenceChunk, EvidenceIndex

ROOT = Path(__file__).resolve().parents[1]


class CatalogTests(unittest.TestCase):
    def test_catalog_search_and_smiles_resolution(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "train.csv"
            columns = ["Pair_ID", "SMILES_A", "SMILES_B"] + [f"{field}_{side}" for side in "AB" for field in DRUG_TEXT_FIELDS]
            row = {column: "" for column in columns}
            row.update({"Pair_ID": "p0", "SMILES_A": "CCO", "SMILES_B": "CCN", "Warning_A": "Monitor carefully.", "Mechanism_A": "Mechanism text."})
            with path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=columns)
                writer.writeheader()
                writer.writerow(row)
            catalog = DrugCatalog(path)
            item = catalog.search("CCO")["items"][0]
            self.assertEqual(catalog.resolve(item["drug_id"]).smiles, "CCO")
            self.assertEqual(catalog.resolve("CCC").smiles, "CCC")
            with self.assertRaises(ValueError):
                catalog.resolve("not-a-smiles!")

    def test_complete_train_test_catalog_deduplicates_and_pages(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            train = Path(directory) / "train.csv"
            test = Path(directory) / "test.csv"
            columns = ["Pair_ID", "SMILES_A", "SMILES_B"] + [f"{field}_{side}" for side in "AB" for field in DRUG_TEXT_FIELDS]

            def write(path, rows):
                with path.open("w", newline="", encoding="utf-8") as handle:
                    writer = csv.DictWriter(handle, fieldnames=columns)
                    writer.writeheader()
                    for pair_id, a, b in rows:
                        row = {column: "" for column in columns}
                        row.update({"Pair_ID": pair_id, "SMILES_A": a, "SMILES_B": b})
                        writer.writerow(row)

            write(train, [("t1", "CCO", "CCN"), ("t2", "CCO", "CCN")])
            write(test, [("x1", "OCC", "CCC"), ("x2", "CCN", "CCC")])
            catalog = DrugCatalog((train, test))
            self.assertEqual(catalog.total, 3)
            self.assertEqual(catalog.row_counts, {"train.csv": 2, "test.csv": 2})
            self.assertEqual(canonicalize_smiles("OCC"), canonicalize_smiles("CCO"))
            id_result = catalog.search(catalog.resolve("CCN").drug_id)
            self.assertEqual(id_result["total"], 1)
            duplicate_alias_id = "mol-" + hashlib.sha256("OCC".encode()).hexdigest()[:12]
            self.assertEqual(catalog.search(duplicate_alias_id)["total"], 1)
            self.assertEqual(catalog.resolve(duplicate_alias_id).smiles, "CCO")
            smiles_result = catalog.search("CCC")
            self.assertEqual(smiles_result["total"], 1)
            first = catalog.search("", limit=2, offset=0)
            second = catalog.search("", limit=2, offset=2)
            self.assertEqual(len(first["items"]), 2)
            self.assertTrue(first["has_more"])
            self.assertEqual(len(second["items"]), 1)
            self.assertFalse(second["has_more"])

    def test_pubchem_name_resolution_requires_exact_canonical_smiles_and_caches(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            catalog = DrugCatalog(self._write_small_catalog(Path(directory) / "train.csv"))
            profile = catalog.resolve("CCO")
            resolver = PubChemNameResolver(Path(directory) / "names.json")
            resolver._fetch_candidates = lambda kind, value: [702]  # type: ignore[method-assign]
            calls = []

            def properties(cid):
                calls.append(cid)
                return {"SMILES": "OCC", "IUPACName": "ethanol"}

            resolver._candidate_properties = properties  # type: ignore[method-assign]
            name, cid = resolver.resolve_profile(profile)
            self.assertEqual((name, cid), ("ethanol", 702))
            catalog.attach_name(profile.smiles, name, cid)
            self.assertEqual(catalog.search("ETHANOL")["items"][0]["display_name"], "ethanol")
            self.assertEqual(resolver.resolve_profile(profile), ("ethanol", 702))
            self.assertEqual(calls, [702])

            other = PubChemNameResolver(Path(directory) / "negative.json")
            other._fetch_candidates = lambda kind, value: [702]  # type: ignore[method-assign]
            other._candidate_properties = lambda cid: {"SMILES": "CCN", "IUPACName": "ethylamine"}  # type: ignore[method-assign]
            self.assertEqual(other.resolve_profile(profile), (None, None))

    @staticmethod
    def _write_small_catalog(path: Path) -> Path:
        columns = ["Pair_ID", "SMILES_A", "SMILES_B"] + [f"{field}_{side}" for side in "AB" for field in DRUG_TEXT_FIELDS]
        row = {column: "" for column in columns}
        row.update({"Pair_ID": "p0", "SMILES_A": "CCO", "SMILES_B": "CCN"})
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader(); writer.writerow(row)
        return path


class EvidenceTests(unittest.TestCase):
    def test_retrieval_is_pair_scoped_and_citations_are_allowlisted(self) -> None:
        chunks = [
            EvidenceChunk("d1", "dataset", "a", "Safety", "Warning", "Pair_ID=p1", ("A123",), "Monitor for bleeding and interaction concerns."),
            EvidenceChunk("d2", "dataset", "b", "Dose", "Absorption", "Pair_ID=p2", (), "Oral absorption information is available."),
            EvidenceChunk("d3", "dataset", "c", "Safety", "Warning", "Pair_ID=p3", (), "Monitor for bleeding risk."),
        ]
        result = EvidenceIndex(chunks).search(["a", "b"], "bleeding interaction safety", limit=4)
        self.assertTrue(result)
        self.assertTrue(all(item["drug_ids"][0] in {"a", "b"} for item in result))
        self.assertTrue(validate_citations({"summary": "Supported [S1]", "citations": ["S1"]}, {"S1"}))
        self.assertFalse(validate_citations({"summary": "Unsupported [S9]", "citations": ["S9"]}, {"S1"}))
        summary = local_summary({"severity": {"label": "Moderate", "probability": 0.6}}, result)
        self.assertIn("model output", summary["summary"])

    def test_index_round_trips_with_citations(self) -> None:
        import tempfile
        chunk = EvidenceChunk("d1", "dataset", "a", "Label", "Warning", "Pair_ID=p", ("A123",), "Monitor for a serious interaction warning.")
        with tempfile.TemporaryDirectory() as directory:
            index = EvidenceIndex([chunk])
            index.save(directory)
            restored = EvidenceIndex.load(directory)
            self.assertEqual(restored.get("d1")["source_references"], ["A123"])
            self.assertTrue(restored.search(["a"], "interaction warning"))


@unittest.skipUnless(importlib.util.find_spec("fastapi"), "FastAPI optional app dependency is not installed")
class ApiIntegrationTests(unittest.TestCase):
    def test_name_search_returns_resolved_catalog_structure(self) -> None:
        from ddi_platform import api
        with tempfile.TemporaryDirectory() as directory:
            catalog = DrugCatalog(CatalogTests._write_small_catalog(Path(directory) / "train.csv"))
            class Resolver:
                resolved_count = 1
                def search_by_name(self, catalog, query):
                    profile = catalog.resolve("CCO")
                    catalog.attach_name(profile.smiles, "ethanol", 702)
                    return [catalog.get(profile.drug_id)]
                def resolve_page(self, catalog, profiles):
                    return None

            api.app.state.catalog, api.app.state.name_resolver = catalog, Resolver()
            result = api.search_drugs(q="ethanol", limit=12, offset=0)
            self.assertEqual(result["total"], 1)
            self.assertEqual(result["items"][0]["display_name"], "ethanol")
            self.assertEqual(result["items"][0]["pubchem_cid"], 702)

    def test_prediction_explanation_and_rag_are_separate_paths(self) -> None:
        from ddi_platform import api
        from ddi_platform.application.catalog import DrugProfile

        profiles = {key: DrugProfile(key, smiles, {field: None for field in DRUG_TEXT_FIELDS})
                    for key, smiles in (("a", "CCO"), ("b", "CCN"))}

        class Catalog:
            def resolve(self, key): return profiles[key]

        class Predictor:
            calls = 0
            def predict(self, a, b):
                self.calls += 1
                return {"severity": {"label": "Moderate", "probability": 0.7},
                        "side_effects": [], "prr": [], "explainability": {}}

        class Evidence:
            def search(self, drug_ids, query, limit=6):
                return [{"doc_id": "e1", "source": "test corpus", "drug_id": drug_ids[0],
                         "title": "Warning", "section": "Warning", "text": "Verified excerpt.",
                         "retrieval_score": 0.02, "source_references": ["A123"]}]

        predictor = Predictor()
        api.app.state.catalog, api.app.state.predictor, api.app.state.evidence, api.app.state.analyses = Catalog(), predictor, Evidence(), {}
        with patch.dict("os.environ", {"DDI_LLM_PROVIDER": "none"}):
            output = api.predict(api.PairRequest(drug_a="a", drug_b="b"))
            explanation = api.explain(api.ExplainRequest(analysis_id=output["analysis_id"]))
        self.assertEqual(output["severity"]["label"], "Moderate")
        self.assertEqual(explanation["evidence"][0]["citation_id"], "S1")
        self.assertEqual(explanation["genai_explanation"]["status"], "unavailable")
        calls = predictor.calls
        api.rag_search(api.RagSearchRequest(drug_a="a", drug_b="b", query="warning"))
        self.assertEqual(predictor.calls, calls, "RAG-only endpoint must not invoke the predictor")


@unittest.skipUnless((ROOT / "artifacts/checkpoints/multitask_final_20261014/model.pt").is_file(), "final model artifacts not installed")
class FinalModelIntegrationTests(unittest.TestCase):
    def test_final_checkpoint_and_adapter_predict_all_heads_on_cpu(self) -> None:
        import torch
        import numpy as np
        from ddi_platform.application.predictor import DDIModelService

        checkpoint_dir = ROOT / "artifacts/checkpoints/multitask_final_20261014"
        service = DDIModelService(
            checkpoint_dir / "model.pt", checkpoint_dir / "pharmacology_adapter.pkl",
            ROOT / "data/raw/train.csv", "cpu", checkpoint_dir / "configuration.json",
            checkpoint_dir / "preprocessing_metadata.json",
            ROOT / "artifacts/runs/multitask_5fold_longer_50ep_20261014/oof_metrics.json",
        )
        catalog = DrugCatalog(ROOT / "data/raw/train.csv")
        profiles = list(catalog.by_smiles.values())
        result = service.predict(profiles[0], profiles[1])
        reversed_result = service.predict(profiles[1], profiles[0])
        self.assertIn(result["severity"]["label"], {"Major", "Moderate", "Minor"})
        self.assertEqual(len(result["side_effects"]), 50)
        self.assertEqual(len(result["prr"]), 50)
        self.assertTrue(all(torch.isfinite(torch.tensor(item["probability"])) for item in result["side_effects"]))
        self.assertTrue(all(torch.isfinite(torch.tensor(item["value"])) for item in result["prr"]))
        self.assertEqual(service.model_info["validation_metrics"], None)
        np.testing.assert_allclose(
            list(result["severity"]["probabilities"].values()),
            list(reversed_result["severity"]["probabilities"].values()), atol=1e-6,
        )
        np.testing.assert_allclose(
            [item["probability"] for item in result["side_effects"]],
            [item["probability"] for item in reversed_result["side_effects"]], atol=1e-6,
        )


if __name__ == "__main__":
    unittest.main()
