from __future__ import annotations

import csv
import hashlib
import importlib.util
import io
import json
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

from ddi_platform.application.catalog import DRUG_TEXT_FIELDS, DrugCatalog, canonicalize_smiles
from ddi_platform.application.name_resolver import PubChemNameResolver
from ddi_platform.application.name_selection import choose_display_name, fallback_label
from ddi_platform.application import explanation
from ddi_platform.application.explanation import local_summary, validate_citations
from ddi_platform.application.rag import EvidenceChunk, EvidenceIndex

ROOT = Path(__file__).resolve().parents[1]


class NameSelectionTests(unittest.TestCase):
    def test_explicit_inn_synonym_precedes_pubchem_title(self) -> None:
        choice = choose_display_name(
            "Lidocaine",
            ["Lignocaine [INN]", "Xylocaine"],
        )
        self.assertEqual((choice.name, choice.kind), ("Lignocaine", "common_generic"))

    def test_readable_pubchem_title_is_the_second_choice(self) -> None:
        choice = choose_display_name("Lidocaine", ["Xylocaine"])
        self.assertEqual((choice.name, choice.kind), ("Lidocaine", "pubchem_title"))

    def test_systematic_title_is_rejected_and_fallback_uses_molecule_id(self) -> None:
        choice = choose_display_name("2-(Diethylamino)-N-(2,6-dimethylphenyl)acetamide")
        self.assertIsNone(choice.name)
        self.assertEqual(fallback_label("mol-ab12"), "Unresolved compound · mol-ab12")


class BinaryProbabilityTests(unittest.TestCase):
    def test_binary_head_logits_are_sigmoided_once_and_thresholded_as_probabilities(self) -> None:
        import torch
        from ddi_platform.application.predictor import DDIModelService

        logits = torch.tensor([-4.0, 0.0, 4.0])
        probabilities = DDIModelService._binary_probabilities(logits)
        torch.testing.assert_close(probabilities, torch.sigmoid(logits))
        self.assertEqual((probabilities >= 0.5).tolist(), [False, True, True])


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
            calls = []

            def properties(smiles):
                calls.append(smiles)
                return [{"CID": 702, "SMILES": "OCC", "IUPACName": "ethanol"}]

            resolver._properties_for_smiles = properties  # type: ignore[method-assign]
            name, cid = resolver.resolve_profile(profile)
            self.assertEqual((name, cid), ("ethanol", 702))
            catalog.attach_name(profile.smiles, name, cid, verified_smiles="OCC",
                                selection_name="Ethanol", name_kind="pubchem_title")
            self.assertEqual(catalog.search("ETHANOL")["items"][0]["display_name"], "Ethanol")
            self.assertTrue(catalog.search("ETHANOL")["items"][0]["name_verified"])
            self.assertEqual(catalog.get(profile.drug_id).smiles, "CCO")
            self.assertEqual(resolver.resolve_profile(profile), ("ethanol", 702))
            self.assertEqual(calls, ["CCO"])

            resolver.cache[canonicalize_smiles("CCO")].update({
                "selection_name": "Ethanol", "pubchem_title": "Ethanol",
                "name_selection_status": "pubchem_title",
            })
            resolver._persist()
            restored = DrugCatalog(self._write_small_catalog(Path(directory) / "train.csv"))
            self.assertEqual(resolver.apply_cached_names(restored), 1)
            self.assertEqual(restored.search("ethanol")["items"][0]["display_name"], "Ethanol")

            other = PubChemNameResolver(Path(directory) / "negative.json")
            other._properties_for_smiles = lambda smiles: [  # type: ignore[method-assign]
                {"CID": 702, "SMILES": "CCN", "IUPACName": "ethylamine"}
            ]
            self.assertEqual(other.resolve_profile(profile), (None, None))

            # A name cannot be attached from a candidate with a different structure.
            catalog.attach_name(profile.smiles, "wrong compound", 703, verified_smiles="CCN")
            self.assertEqual(catalog.get(profile.drug_id).display_name, "Ethanol")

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


class ExplanationProviderTests(unittest.TestCase):
    evidence = [{"source": "test", "title": "Warning", "section": "Warning",
                 "url_or_identifier": "source-1", "text": "Verified evidence excerpt."}]

    @staticmethod
    def _http_error(status: int, code: str, message: str) -> urllib.error.HTTPError:
        body = json.dumps({"error": {"code": code, "message": message}}).encode()
        return urllib.error.HTTPError("https://provider.invalid/chat/completions", status,
                                      "provider error", {}, io.BytesIO(body))

    @staticmethod
    def _response(content: str) -> io.BytesIO:
        envelope = {"choices": [{"message": {"content": content}}]}
        return io.BytesIO(json.dumps(envelope).encode())

    def _configured_env(self):
        return patch.dict("os.environ", {
            "DDI_LLM_PROVIDER": "openai", "DDI_LLM_MODEL": "test-model",
            "DDI_LLM_API_KEY": "test-secret-key-never-log", "DDI_LLM_TIMEOUT_SECONDS": "3",
        })

    def test_http_failures_are_categorized_without_logging_secrets(self) -> None:
        cases = [
            (401, "invalid_api_key", "Incorrect API key provided: test-secret-key-never-log", "authentication_error"),
            (429, "insufficient_quota", "You exceeded your current quota", "quota_exceeded"),
            (429, "rate_limit_exceeded", "Too many requests", "rate_limited"),
            (404, "model_not_found", "The model does not exist", "model_unavailable"),
        ]
        for http_status, code, message, expected_status in cases:
            with self.subTest(status=expected_status), self._configured_env(), \
                    patch.object(explanation.urllib.request, "urlopen", side_effect=self._http_error(http_status, code, message)), \
                    self.assertLogs(explanation.logger, level="WARNING") as captured:
                result = explanation.generate_explanation({}, list(self.evidence))
            self.assertEqual(result["status"], expected_status)
            self.assertIn(f"HTTP {http_status}", result["message"])
            self.assertNotIn("test-secret-key-never-log", result["message"])
            self.assertTrue(all("test-secret-key-never-log" not in line for line in captured.output))

    def test_timeout_and_connectivity_have_distinct_statuses(self) -> None:
        for exception, expected in ((TimeoutError(), "timeout"),
                                    (urllib.error.URLError(TimeoutError("socket timeout")), "timeout"),
                                    (urllib.error.URLError("connection refused"), "connectivity_error")):
            with self.subTest(status=expected), self._configured_env(), \
                    patch.object(explanation.urllib.request, "urlopen", side_effect=exception):
                result = explanation.generate_explanation({}, list(self.evidence))
            self.assertEqual(result["status"], expected)

    def test_malformed_json_schema_and_unretrieved_citations_are_distinguished(self) -> None:
        invalid_outputs = [
            ("not json", "malformed_json"),
            (json.dumps({"summary": "partial"}), "schema_validation_failed"),
            (json.dumps({"summary": "Unsupported [S9]", "severity_explanation": "x",
                         "top_side_effects": [], "evidence_quality": "x", "limitations": [],
                         "safety_note": "x", "citations": ["S9"]}), "citation_validation_failed"),
        ]
        for content, expected in invalid_outputs:
            with self.subTest(status=expected), self._configured_env(), \
                    patch.object(explanation.urllib.request, "urlopen", side_effect=[self._response(content), self._response(content)]), \
                    self.assertLogs(explanation.logger, level="WARNING"):
                result = explanation.generate_explanation({}, list(self.evidence))
            self.assertEqual(result["status"], expected)
            self.assertNotEqual(result["status"], "available")


@unittest.skipUnless(importlib.util.find_spec("fastapi"), "FastAPI optional app dependency is not installed")
class ApiIntegrationTests(unittest.TestCase):
    def test_predict_api_preserves_all_binary_probability_values(self) -> None:
        from ddi_platform import api
        from ddi_platform.application.catalog import DrugProfile

        profiles = {key: DrugProfile(key, smiles, {field: None for field in DRUG_TEXT_FIELDS})
                    for key, smiles in (("a", "CCO"), ("b", "CCN"))}
        probabilities = [0.0003, 0.5] + [0.125] * 48

        class Catalog:
            def resolve(self, key): return profiles[key]

        class Predictor:
            def predict(self, a, b):
                return {"side_effects": [
                    {"name": f"event_{index}", "probability": probability,
                     "present": probability >= 0.5}
                    for index, probability in enumerate(probabilities)
                ], "severity": {}, "prr": [], "explainability": {}}

        api.app.state.catalog = Catalog()
        api.app.state.predictor = Predictor()
        api.app.state.analyses = {}
        response = api.predict(api.PairRequest(drug_a="a", drug_b="b"))
        self.assertEqual(len(response["side_effects"]), 50)
        by_name = {item["name"]: item for item in response["side_effects"]}
        self.assertEqual(by_name["event_0"]["probability"], 0.0003)
        self.assertFalse(by_name["event_0"]["present"])
        self.assertEqual(by_name["event_1"]["probability"], 0.5)
        self.assertTrue(by_name["event_1"]["present"])

    def test_name_search_returns_resolved_catalog_structure(self) -> None:
        from ddi_platform import api
        with tempfile.TemporaryDirectory() as directory:
            catalog = DrugCatalog(CatalogTests._write_small_catalog(Path(directory) / "train.csv"))
            class Resolver:
                resolved_count = 1
                def search_by_name(self, catalog, query):
                    profile = catalog.resolve("CCO")
                    catalog.attach_name(profile.smiles, "ethanol", 702, verified_smiles="OCC",
                                        selection_name="Ethanol", name_kind="pubchem_title")
                    return [catalog.get(profile.drug_id)]
                def resolve_page(self, catalog, profiles):
                    return None

            api.app.state.catalog, api.app.state.name_resolver = catalog, Resolver()
            result = api.search_drugs(q="ethanol", limit=12, offset=0)
            self.assertEqual(result["total"], 1)
            self.assertEqual(result["items"][0]["display_name"], "Ethanol")
            self.assertEqual(result["items"][0]["pubchem_cid"], 702)

    def test_medicine_search_uses_local_cache_without_external_lookup(self) -> None:
        from ddi_platform import api
        with tempfile.TemporaryDirectory() as directory:
            catalog = DrugCatalog(CatalogTests._write_small_catalog(Path(directory) / "train.csv"))
            profile = catalog.resolve("CCO")
            catalog.attach_name(profile.smiles, "ethanol", 702, verified_smiles="OCC",
                                selection_name="Ethanol", name_kind="pubchem_title")
            profile = catalog.get(profile.drug_id)

            class Resolver:
                def rxnorm_candidates(self, query): raise AssertionError("typing path must stay local")
            api.app.state.catalog, api.app.state.name_resolver = catalog, Resolver()
            result = api.search_medicines(q="formulation query", limit=12)
            self.assertEqual(result["lookup_status"], "no_matches")
            local = api.search_medicines(q="ethanol", limit=12)
            self.assertEqual(local["lookup_status"], "local")
            self.assertEqual(local["items"][0]["drug_id"], profile.drug_id)

    def test_supported_catalogue_is_local_first_and_excludes_unresolved_profiles(self) -> None:
        from ddi_platform import api
        with tempfile.TemporaryDirectory() as directory:
            catalog = DrugCatalog(CatalogTests._write_small_catalog(Path(directory) / "train.csv"))
            profile = catalog.resolve("CCO")
            catalog.attach_name(profile.smiles, "ethanol", 702, verified_smiles="OCC",
                                selection_name="Ethanol", name_kind="common_generic")

            class Resolver:
                def rxnorm_candidates(self, query): raise AssertionError("local match must bypass external lookup")

            api.app.state.catalog, api.app.state.name_resolver = catalog, Resolver()
            page = api.supported_medicines(limit=100, offset=0)
            self.assertEqual(page["total"], 1)
            self.assertEqual(page["items"][0]["active_ingredient"], "Ethanol")
            result = api.search_medicines(q="ethanol", limit=12)
            self.assertEqual(result["lookup_status"], "local")
            self.assertEqual(result["items"][0]["drug_id"], profile.drug_id)

    def test_rxnorm_product_lookup_is_cached_and_handles_missing_structure_without_substitution(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            resolver = PubChemNameResolver(Path(directory) / "names.json")
            replies = [
                {"approximateGroup": {"candidate": [{"rxcui": "123", "name": "Example Brand 10 mg tablet", "tty": "SBD", "score": "100"}]}},
                {"propConceptGroup": {"propConcept": [
                    {"propName": "Active Ingredient", "propValue": "example ingredient"},
                    {"propName": "Dose Form", "propValue": "Oral Tablet"},
                    {"propName": "Brand Name", "propValue": "Example Brand"},
                ]}},
            ]
            with patch.object(resolver, "_rxnorm_request", side_effect=replies) as request:
                result = resolver.rxnorm_candidates("Example Brand")
                self.assertEqual(result[0]["rxcui"], "123")
                self.assertEqual(result[0]["ingredients"], "example ingredient")
                self.assertEqual(result[0]["dose_form"], "Oral Tablet")
                self.assertEqual(resolver.rxnorm_candidates("Example Brand"), result)
                self.assertEqual(request.call_count, 2)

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
        from ddi_platform import api
        api.app.state.catalog = catalog
        api.app.state.predictor = service
        api.app.state.analyses = {}
        result = api.predict(api.PairRequest(drug_a=profiles[0].drug_id, drug_b=profiles[1].drug_id))
        reversed_result = api.predict(api.PairRequest(drug_a=profiles[1].drug_id, drug_b=profiles[0].drug_id))
        result = {key: value for key, value in result.items() if key != "analysis_id"}
        reversed_result = {key: value for key, value in reversed_result.items() if key != "analysis_id"}
        self.assertEqual(result["drug_a"]["smiles"], profiles[0].smiles)
        self.assertEqual(result["drug_b"]["smiles"], profiles[1].smiles)
        self.assertIn(result["severity"]["label"], {"Major", "Moderate", "Minor"})
        self.assertEqual(len(result["side_effects"]), 50)
        self.assertEqual(len(result["prr"]), 50)
        self.assertTrue(all(torch.isfinite(torch.tensor(item["probability"])) for item in result["side_effects"]))
        self.assertTrue(all(0.0 <= item["probability"] <= 1.0 for item in result["side_effects"]))
        self.assertTrue(all(item["present"] == (item["probability"] >= 0.5)
                            for item in result["side_effects"]))
        self.assertTrue(all(torch.isfinite(torch.tensor(item["value"])) for item in result["prr"]))
        self.assertEqual(len(result["prr"]), 50)
        self.assertEqual(service.model_info["validation_metrics"], None)
        np.testing.assert_allclose(
            list(result["severity"]["probabilities"].values()),
            list(reversed_result["severity"]["probabilities"].values()), atol=1e-6,
        )
        np.testing.assert_allclose(
            [item["probability"] for item in result["side_effects"]],
            [item["probability"] for item in reversed_result["side_effects"]], atol=1e-6,
        )
        np.testing.assert_allclose(
            [item["value"] for item in result["prr"]],
            [item["value"] for item in reversed_result["prr"]], atol=1e-6,
        )


if __name__ == "__main__":
    unittest.main()
