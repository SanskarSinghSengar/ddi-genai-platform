from __future__ import annotations

import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from ddi_platform.application.medicine_importer import MedicineImporter
from ddi_platform.application.medicine_sources import DailyMedClient, PubChemClient, RxNormClient, SourceUnavailable
from ddi_platform.application.medicine_store import MedicineRecord, MedicineStore


class FakeHttp:
    def __init__(self, responses):
        self.responses = responses
        self.calls = []

    def get(self, path, *, params=None, accept="application/json"):
        self.calls.append((path, params, accept))
        value = self.responses.get(path)
        if isinstance(value, Exception):
            raise value
        return value


class SourceClientTests(unittest.TestCase):
    def test_pubchem_extracts_chemical_properties_and_synonyms(self):
        http = FakeHttp({
            "compound/name/aspirin/cids/JSON": {"IdentifierList": {"CID": [2244]}},
            "compound/cid/2244/property/MolecularFormula,CanonicalSMILES,IsomericSMILES,InChI,InChIKey/JSON": {
                "PropertyTable": {"Properties": [{"CID": 2244, "MolecularFormula": "C9H8O4", "ConnectivitySMILES": "CC(=O)Oc1ccccc1C(=O)O", "SMILES": "CC(=O)Oc1ccccc1C(=O)O", "InChIKey": "BSYNRYMUTXBXSQ-UHFFFAOYSA-N"}]}},
            "compound/cid/2244/synonyms/JSON": {"InformationList": {"Information": [{"Synonym": ["Aspirin", "Acetylsalicylic acid"]}]}}
        })
        results = PubChemClient(http).search("aspirin")
        self.assertEqual(results[0].cid, 2244)
        self.assertEqual(results[0].molecular_formula, "C9H8O4")
        self.assertIn("Acetylsalicylic acid", results[0].synonyms)

    def test_rxnorm_reads_product_fields_and_preserves_multiple_ingredients(self):
        http = FakeHttp({
            "rxcui.json": {"idGroup": {"rxnormId": ["123"]}},
            "rxcui/123/properties.json": {"properties": {"rxcui": "123", "name": "Drug 5 MG / DrugB 10 MG Oral Tablet [Brand X]", "tty": "SBD"}},
            "rxcui/123/allrelated.json": {"allRelatedGroup": {"conceptGroup": [
                {"tty": "IN", "conceptProperties": [{"rxcui": "1", "name": "Drug"}, {"rxcui": "2", "name": "DrugB"}]},
                {"tty": "BN", "conceptProperties": [{"rxcui": "99", "name": "Brand X"}]},
            ]}},
        })
        result = RxNormClient(http).search("Brand X")[0]
        self.assertEqual(result.rxcui, "123")
        self.assertEqual(len(result.ingredients), 2)
        self.assertIn("Brand X", result.brand_names)
        self.assertEqual(result.strength, "5 MG / 10 MG")
        self.assertEqual(result.dosage_form, "Oral Tablet")

    def test_ingredient_concepts_do_not_inherit_related_product_brands(self):
        http = FakeHttp({
            "rxcui/1/properties.json": {"properties": {"rxcui": "1", "name": "aspirin", "tty": "IN"}},
            "rxcui/1/allrelated.json": {"allRelatedGroup": {"conceptGroup": [
                {"tty": "BN", "conceptProperties": [{"rxcui": "2", "name": "Combination Brand"}]},
                {"tty": "IN", "conceptProperties": [{"rxcui": "1", "name": "aspirin"}]},
            ]}},
        })
        concept = RxNormClient(http).concept("1")
        self.assertEqual(concept.brand_names, [])
        self.assertEqual(concept.ingredients[0]["name"], "aspirin")

    def test_dailymed_sections_keep_spl_identity_and_source_url(self):
        xml = """<document xmlns="urn:test"><section><code displayName="BOXED WARNING"/><text>Serious risk.</text></section><section><title>CONTRAINDICATIONS</title><text>Do not use.</text></section></document>"""
        http = FakeHttp({"spls.json": {"data": [{"setid": "abc-123", "title": "Drug label"}]}, "spls/abc-123.xml": __import__("xml.etree.ElementTree", fromlist=["ElementTree"]).fromstring(xml)})
        label = DailyMedClient(http).labels_for_rxcui("123")[0]
        self.assertEqual(label.spl_id, "abc-123")
        self.assertIn("Serious risk", label.boxed_warning)
        self.assertIn("abc-123", label.source_url)

    def test_source_unavailable_is_a_clear_retryable_service_error(self):
        http = FakeHttp({"rxcui.json": SourceUnavailable("network unavailable")})
        with self.assertRaisesRegex(SourceUnavailable, "network unavailable"):
            RxNormClient(http).search("aspirin")

    def test_rest_client_retries_rate_limit_before_returning_json(self):
        from urllib.error import HTTPError
        from unittest.mock import Mock
        from ddi_platform.application import medicine_sources
        response = Mock()
        response.__enter__ = Mock(return_value=response)
        response.__exit__ = Mock(return_value=False)
        response.read.return_value = b'{"ok": true}'
        limited = HTTPError("https://example.test/x", 429, "rate limited", {"Retry-After": "0"}, None)
        client = medicine_sources.RestClient("https://example.test", retries=1, interval=0)
        with patch.object(medicine_sources, "urlopen", side_effect=[limited, response]) as request:
            self.assertEqual(client.get("x"), {"ok": True})
        self.assertEqual(request.call_count, 2)


class StoreAndImporterTests(unittest.TestCase):
    def setUp(self):
        self.temp = Path(".codex-test-tmp") / f"catalogue_{self._testMethodName}"
        self.temp.mkdir(parents=True, exist_ok=True)
        for path in self.temp.iterdir():
            if path.is_file():
                path.unlink()
        self.store = MedicineStore(self.temp / "catalog.sqlite")

    def tearDown(self):
        from ddi_platform import api
        if hasattr(api.app.state, "medicine_store"):
            del api.app.state.medicine_store
        if hasattr(api.app.state, "medicine_importer"):
            del api.app.state.medicine_importer
        for path in self.temp.iterdir():
            if path.is_file():
                path.unlink()
        self.temp.rmdir()

    def test_upsert_deduplicates_and_preserves_child_records(self):
        record = MedicineRecord("Drug X", rxnorm_rxcui="123", aliases=[{"alias": "Brand X", "type": "brand", "source": "RxNorm"}], ingredients=[{"name": "Drug X", "rxcui": "1"}], source_urls=[{"source": "RxNorm", "url": "https://example.test/rx"}])
        first, created = self.store.upsert(record)
        second, created_again = self.store.upsert(record)
        self.assertEqual(first, second)
        self.assertTrue(created)
        self.assertFalse(created_again)
        self.assertEqual(self.store.counts()["records"], 1)
        self.assertEqual(self.store.export_record(first)["aliases"][0]["alias"], "Brand X")

    def test_failed_refresh_clears_stale_structure_and_support_flag(self):
        verified = MedicineRecord("Drug X", pubchem_cid=44, isomeric_smiles="CCO", rxnorm_rxcui="44",
                                  verification_status="verified", model_supported=True, model_profile_id="profile-44")
        medicine_id, _ = self.store.upsert(verified)
        refreshed = MedicineRecord("Drug X", rxnorm_rxcui="44", verification_status="unverified_structure",
                                   verification_details="No unique structure")
        self.store.upsert(refreshed)
        item = self.store.export_record(medicine_id)
        self.assertIsNone(item["pubchem_cid"])
        self.assertIsNone(item["isomeric_smiles"])
        self.assertFalse(item["model_supported"])
        self.assertIsNone(item["model_profile_id"])

    def test_exact_structure_and_complete_model_fields_are_required(self):
        profile = SimpleNamespace(drug_id="model-ethanol", fields={"Indication": "indication", "Warning": "warning", "CYP450_Enzymes": "CYP2C9"})
        catalog = SimpleNamespace(by_canonical={"CCO": profile})
        importer = MedicineImporter(self.store, model_catalog=catalog)
        class Rx:
            def search(self, name):
                from ddi_platform.application.medicine_sources import RxNormConcept
                return [RxNormConcept("5", "ethanol", generic_name="ethanol", ingredients=[{"name": "ethanol", "rxcui": "5"}], source_url="https://rx.test/5")]
        class Pc:
            def search(self, name, limit=10):
                from ddi_platform.application.medicine_sources import PubChemCompound
                return [PubChemCompound(702, molecular_formula="C2H6O", canonical_smiles="CCO", isomeric_smiles="CCO", source_url="https://pubchem.test/702")]
        class Dm:
            def labels_for_rxcui(self, rxcui, limit=5):
                return []
        importer.rxnorm, importer.pubchem, importer.dailymed = Rx(), Pc(), Dm()
        with patch("ddi_platform.application.medicine_importer.canonicalize_smiles", side_effect=lambda smiles: smiles):
            result = importer.import_name("ethanol")
        self.assertEqual(result.status, "imported")
        item = self.store.export_record(result.medicine_ids[0])
        self.assertTrue(item["model_supported"])
        self.assertEqual(item["model_profile_id"], profile.drug_id)

    def test_ambiguous_pubchem_candidates_remain_unverified_unsupported(self):
        from ddi_platform.application.medicine_sources import RxNormConcept, PubChemCompound
        class Rx:
            def search(self, name):
                return [RxNormConcept("8", "ambiguous medicine", generic_name="ambiguous medicine")]
        class Pc:
            def search(self, name, limit=10):
                return [PubChemCompound(1, isomeric_smiles="CCO"), PubChemCompound(2, isomeric_smiles="CCN")]
        class Dm:
            def labels_for_rxcui(self, rxcui, limit=5):
                return []
        result = MedicineImporter(self.store, rxnorm=Rx(), pubchem=Pc(), dailymed=Dm()).import_name("ambiguous medicine")
        item = self.store.export_record(result.medicine_ids[0])
        self.assertEqual(item["verification_status"], "unverified_structure")
        self.assertFalse(item["model_supported"])

    def test_missing_or_invalid_structure_is_not_verified(self):
        from ddi_platform.application.medicine_sources import RxNormConcept, PubChemCompound
        class Rx:
            def search(self, name):
                return [RxNormConcept("9", "unresolved product", generic_name="unresolved product")]
        class Pc:
            def __init__(self, compound): self.compound = compound
            def search(self, name, limit=10): return [self.compound]
        class Dm:
            def labels_for_rxcui(self, rxcui, limit=5): return []
        importer = MedicineImporter(self.store, rxnorm=Rx(), dailymed=Dm())
        importer.pubchem = Pc(PubChemCompound(9, isomeric_smiles=None, canonical_smiles=None))
        missing = importer.import_name("unresolved product")
        self.assertEqual(self.store.export_record(missing.medicine_ids[0])["verification_status"], "unverified_structure")
        importer.pubchem = Pc(PubChemCompound(10, isomeric_smiles="not smiles"))
        with patch("ddi_platform.application.medicine_importer.canonicalize_smiles", side_effect=ValueError("invalid SMILES")):
            invalid = importer.import_name("invalid structure product")
        invalid_item = self.store.export_record(invalid.medicine_ids[0])
        self.assertEqual(invalid_item["verification_status"], "unverified_structure")
        self.assertFalse(invalid_item["model_supported"])

    def test_combination_import_never_uses_only_first_ingredient(self):
        from ddi_platform.application.medicine_sources import RxNormConcept, PubChemCompound
        class Rx:
            def search(self, name):
                return [RxNormConcept("11", "A 5 MG / B 10 MG Oral Tablet", generic_name="A", ingredients=[{"name": "A", "rxcui": "1"}, {"name": "B", "rxcui": "2"}])]
        class Pc:
            def __init__(self): self.queries = []
            def search(self, name, limit=10):
                self.queries.append(name)
                return [PubChemCompound(11, isomeric_smiles="CCO", synonyms=["A"])]
        class Dm:
            def labels_for_rxcui(self, rxcui, limit=5): return []
        pubchem = Pc()
        result = MedicineImporter(self.store, rxnorm=Rx(), pubchem=pubchem, dailymed=Dm()).import_name("combo")
        item = self.store.export_record(result.medicine_ids[0])
        self.assertEqual(pubchem.queries, ["A 5 MG / B 10 MG Oral Tablet"])
        self.assertIsNone(item["pubchem_cid"])
        self.assertIn("full-product", item["verification_details"])

    def test_rxnorm_outage_is_recorded_without_creating_a_medicine(self):
        class Rx:
            def search(self, name): raise SourceUnavailable("offline")
        result = MedicineImporter(self.store, rxnorm=Rx()).import_name("example")
        self.assertEqual(result.status, "failed")
        self.assertEqual(self.store.counts()["records"], 0)

    def test_dropdown_search_uses_supported_sqlite_cache_without_remote_calls(self):
        from ddi_platform import api
        profile = SimpleNamespace(drug_id="model-ethanol", smiles="CCO", fields={"Indication": "x", "Warning": "y", "CYP450_Enzymes": "z"})
        record = {"medicine_id": 1, "model_profile_id": profile.drug_id, "isomeric_smiles": "CCO", "generic_name": "ethanol",
                  "brand_name": "Example Brand", "strength": "5 MG", "dosage_form": "Tablet", "rxnorm_rxcui": "12",
                  "rxnorm_tty": "SCD", "verification_status": "verified",
                  "aliases": [{"alias": "Example Brand", "type": "brand", "source": "RxNorm"}],
                  "ingredients": [{"name": "ethanol"}]}
        class Store:
            def search(self, query, limit=25, offset=0, *, model_supported=None): return {"items": [record], "total": 1}
        structure = {"identity_id": "structure:ethanol", "kind": "chemical_structure", "structure_id": "ethanol",
                     "display_name": "Ethanol", "smiles": "CCO", "synonyms": [], "model_profile_id": profile.drug_id,
                     "model_profile_exact_match": True, "model_compatible": True, "pubchem_resolved": True}
        product = {"identity_id": "product:source", "kind": "product", "product_rxcui": "11", "product_tty": "SCD",
                   "canonical_name": "ethanol 5 MG Tablet", "brand_names": [], "ingredients": ["ethanol"],
                   "structure_ids": ["ethanol"], "combination_product": False}
        class Identities:
            structures = {"ethanol": structure}
            products = {"product:source": product}
            catalog = SimpleNamespace(by_id={profile.drug_id: profile})
            @staticmethod
            def _product_item(value):
                return {**value, "model_profile_id": profile.drug_id, "model_profile_exact_match": True,
                        "model_compatible": True}
            @staticmethod
            def detail(identity_id):
                if identity_id == "medicine:1":
                    return {"identity_id": identity_id, "kind": "product", "canonical_name": "ethanol",
                            "model_profile_id": profile.drug_id, "model_profile_exact_match": True,
                            "model_compatible": True, "combination_product": False,
                            "ingredients": [{"name": "ethanol"}]}
                return None
        catalog = SimpleNamespace(by_id={profile.drug_id: profile})
        api.app.state.catalog = catalog
        api.app.state.medicine_store = Store()
        api.app.state.identity_catalog = Identities()
        with patch.object(api, "_medicine_search_item", return_value={"drug_id": profile.drug_id, "predictable": True}):
            result = api.search_medicines(q="Example Brand", limit=12, offset=0)
        self.assertEqual(result["lookup_status"], "local")
        self.assertEqual(result["items"][0]["display_name"], "Ethanol")
        self.assertIn("Example Brand", result["items"][0]["aliases"])

    def test_knowledge_search_is_local_and_external_import_is_explicit(self):
        from ddi_platform import api
        api.app.state.medicine_store = self.store
        self.store.upsert(MedicineRecord("example", aliases=[{"alias": "Example Brand", "type": "brand", "source": "RxNorm"}]))
        self.assertEqual(api.knowledge_medicines(q="Example Brand", limit=25, offset=0)["total"], 1)
        calls = []
        class Importer:
            def import_batch(self, names, *, max_items):
                calls.append((names, max_items))
                return [SimpleNamespace(query=names[0], status="imported")]
        api.app.state.medicine_importer = Importer()
        result = api.import_knowledge_medicines(api.MedicineImportRequest(names=["example"]))
        self.assertEqual(calls, [(["example"], 100)])
        self.assertEqual(result["results"][0]["status"], "imported")

    def test_batch_is_deduplicated_and_hard_capped(self):
        class Rx:
            def search(self, name):
                return []
        importer = MedicineImporter(self.store, rxnorm=Rx())
        results = importer.import_batch(["A", "a", "B", "C"], max_items=2)
        self.assertEqual([r.query for r in results], ["A", "B"])
        with self.assertRaises(ValueError):
            importer.import_batch([], max_items=101)


if __name__ == "__main__":
    unittest.main()
