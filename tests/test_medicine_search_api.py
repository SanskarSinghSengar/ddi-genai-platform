from __future__ import annotations

import asyncio
import csv
import json
import unittest
import sys
import types
from types import SimpleNamespace
from unittest.mock import patch
from urllib.parse import urlencode

# The route tests don't execute inference. Stub the heavyweight predictor import
# so medicine API behavior can be tested where Windows Application Control
# blocks the RDKit binary dependency.
if "ddi_platform.application.predictor" not in sys.modules:
    predictor_stub = types.ModuleType("ddi_platform.application.predictor")
    predictor_stub.DDIModelService = object
    sys.modules["ddi_platform.application.predictor"] = predictor_stub

from ddi_platform import api


class FakeIdentities:
    def __init__(self):
        self.structures = {
            "s1": {"identity_id": "structure:s1", "kind": "chemical_structure", "structure_id": "s1",
                   "display_name": "Acetaminophen", "canonical_name": "N-(4-hydroxyphenyl)acetamide",
                   "name_type": "common_generic", "synonyms": ["Paracetamol"], "pubchem_resolved": True,
                   "smiles": "CC(O)=O",
                   "model_profile_id": "p1", "model_profile_exact_match": True, "model_compatible": True},
            "s2": {"identity_id": "structure:s2", "kind": "chemical_structure", "structure_id": "s2",
                   "display_name": "Aspirin", "canonical_name": "2-acetyloxybenzoic acid",
                   "name_type": "pubchem_title", "synonyms": ["acetylsalicylic acid"], "pubchem_resolved": True,
                   "smiles": "CC(=O)Oc1ccccc1C(=O)O",
                   "model_profile_id": "p2", "model_profile_exact_match": True, "model_compatible": True,
                   "compatibility_reason": "No exact model profile exists."},
            "s3": {"identity_id": "structure:s3", "kind": "chemical_structure", "structure_id": "s3",
                   "display_name": "Systematic compound", "canonical_name": "Long IUPAC name",
                   "name_type": "iupac_name", "synonyms": [], "pubchem_resolved": True,
                   "smiles": "CCC",
                   "model_profile_id": "p3", "model_profile_exact_match": True, "model_compatible": True},
        }
        self.products = {
            "product:1": {"identity_id": "product:1", "product_rxcui": "1", "product_tty": "SBD",
                          "canonical_name": "warfarin 5 MG Oral Tablet [Jantoven]", "brand_names": ["Jantoven"],
                          "ingredients": ["warfarin"], "structure_ids": ["s3"], "combination_product": False},
            "product:2": {"identity_id": "product:2", "product_rxcui": "2", "product_tty": "SCD",
                          "canonical_name": "acetaminophen 500 MG Oral Tablet", "brand_names": [],
                          "ingredients": ["acetaminophen"], "structure_ids": ["s1"], "combination_product": False},
            "product:3": {"identity_id": "product:3", "product_rxcui": "3", "product_tty": "SCD",
                          "canonical_name": "acetaminophen / aspirin Oral Tablet", "brand_names": [],
                          "ingredients": ["acetaminophen", "aspirin"], "structure_ids": ["s1", "s2"],
                          "combination_product": True}
        }

    def _product_item(self, product):
        profile_id = {"product:1": "p3", "product:2": "p1", "product:3": None}[product["identity_id"]]
        return {**product, "kind": "product", "model_profile_id": profile_id,
                "model_profile_exact_match": bool(profile_id), "model_compatible": bool(profile_id)}

    def detail(self, identity_id):
        return None


class MedicineSearchApiTests(unittest.TestCase):
    def setUp(self):
        self.identities = FakeIdentities()
        self.identities.catalog = SimpleNamespace(by_id={
            profile_id: SimpleNamespace(drug_id=profile_id)
            for profile_id in ("p1", "p2", "p3")
        })
        self.state = patch.multiple(
            api.app.state,
            identity_catalog=self.identities,
            medicine_store=None,
            catalog=SimpleNamespace(),
            name_resolver=SimpleNamespace(search_by_name=lambda *_: []),
            create=True,
        )
        self.state.start()
        self.addCleanup(self.state.stop)

    def search(self, q="", limit=100, offset=0):
        return api.search_medicines(q, limit, offset)

    @staticmethod
    def http_get(path, params):
        sent = []
        async def receive():
            return {"type": "http.request", "body": b"", "more_body": False}
        async def send(message):
            sent.append(message)
        query = urlencode(params).encode()
        scope = {"type": "http", "asgi": {"version": "3.0", "spec_version": "2.3"},
                 "http_version": "1.1", "method": "GET", "scheme": "http", "path": path,
                 "raw_path": path.encode(), "query_string": query, "headers": [(b"host", b"testserver")],
                 "client": ("127.0.0.1", 12345), "server": ("testserver", 80)}
        asyncio.run(api.app(scope, receive, send))
        response = next(message for message in sent if message["type"] == "http.response.start")
        body = b"".join(message.get("body", b"") for message in sent if message["type"] == "http.response.body")
        return response["status"], json.loads(body)

    def test_open_lists_unique_supported_generics_and_paginates_alphabetically(self):
        first = self.search(limit=1)
        second = self.search(limit=1, offset=1)
        self.assertEqual(first["total"], 2)
        self.assertEqual(first["catalog_total"], 2)
        self.assertEqual(first["items"][0]["kind"], "product")
        self.assertEqual(second["items"][0]["kind"], "product")
        self.assertEqual(first["items"][0]["display_name"], "Acetaminophen")
        self.assertEqual(second["items"][0]["display_name"], "Warfarin")
        all_items = self.search()["items"]
        self.assertEqual(len({item["identity_id"] for item in all_items}), 2)
        self.assertEqual(len({item["model_profile_id"] for item in all_items}), 2)
        self.assertTrue(all(item["kind"] == "product" for item in all_items))
        self.assertTrue(all(not item["display_name"].startswith("dataset-structure-") for item in all_items))
        self.assertTrue(all(not item["combination_product"] and item["model_compatible"] for item in all_items))

    def test_aliases_find_verified_products_and_brand_searches_keep_relationship(self):
        alias = self.search("paracetamol")["items"]
        self.assertTrue(alias)
        self.assertTrue(all(item["kind"] == "product" for item in alias))
        self.assertEqual(alias[0]["display_name"], "Acetaminophen")
        canonical = self.search("acetaminophen")["items"]
        self.assertEqual(alias[0]["identity_id"], canonical[0]["identity_id"])
        brand = self.search("jantoven")["items"]
        self.assertEqual(brand[0]["display_name"], "Warfarin")
        self.assertEqual(self.search("aspirin")["items"], [])
        self.assertEqual(self.search("Long IUPAC name")["items"], [])
        self.assertEqual(self.search("dataset-structure-s1")["items"], [])

    def test_chemical_synonym_never_returns_a_standalone_structure(self):
        result = self.search("paracetamol")
        self.assertTrue(all(item["kind"] == "product" for item in result["items"]))
        self.assertEqual(result["items"][0]["display_name"], "Acetaminophen")

    def test_combination_products_are_excluded_from_the_generic_catalogue(self):
        self.assertFalse(any(item["combination_product"] for item in self.search()["items"]))

    def test_chemical_only_lookup_does_not_call_name_resolver(self):
        resolver = SimpleNamespace(search_by_name=lambda *_: self.fail("chemical resolver must not be called"))
        with patch.object(api.app.state, "name_resolver", resolver):
            result = self.search("Long IUPAC name")
        self.assertEqual(result["items"], [])

    def test_real_audit_supports_common_medicine_aliases_without_systematic_labels(self):
        from test_identity_catalog import build_catalog
        from ddi_platform.application.medicine_store import MedicineStore

        identities = build_catalog()
        store = MedicineStore(api.ROOT / "artifacts/medicine_catalog/medicines.sqlite3")
        records = store.search("", limit=100, offset=0)["items"]
        with (api.ROOT / "reports/ingredient_brand_mapping_20261112/master_ingredient_list.csv").open(encoding="utf-8-sig", newline="") as handle:
            master = {row["pubchem_inchikey"]: row for row in csv.DictReader(handle) if row.get("pubchem_inchikey")}
        with (api.ROOT / "reports/ingredient_brand_mapping_20261112/dataset_structure_inventory.csv").open(encoding="utf-8-sig", newline="") as handle:
            inventory = {row["ingredient_id"]: row for row in csv.DictReader(handle)}
        canonical_inputs = {}
        for record in records:
            master_row = master.get(record.get("inchikey"))
            if not master_row:
                continue
            profile = identities.catalog.by_id.get(inventory[master_row["ingredient_id"]]["model_profile_id"])
            if profile:
                for smiles in (record.get("isomeric_smiles"), record.get("canonical_smiles")):
                    if smiles:
                        canonical_inputs[smiles] = profile.smiles
                canonical_inputs[profile.smiles] = profile.smiles
        identities.catalog.by_canonical = {profile.smiles: profile for profile in identities.catalog.by_id.values()}
        identities.medicine_store = store
        original = (api.app.state.identity_catalog, api.app.state.medicine_store,
                    api.app.state.catalog, api.app.state.name_resolver)
        api.app.state.identity_catalog = identities
        api.app.state.medicine_store = store
        api.app.state.catalog = SimpleNamespace()
        api.app.state.name_resolver = SimpleNamespace(search_by_name=lambda *_: [])
        try:
            with patch("ddi_platform.application.identity_catalog.canonicalize_smiles",
                       side_effect=lambda smiles: canonical_inputs.get(smiles, smiles)):
                status, browse = self.http_get("/medicines/search", {"limit": 100, "offset": 0})
            self.assertEqual(status, 200)
            self.assertEqual(browse["total"], 91)
            self.assertEqual(browse["catalog_total"], 91)
            self.assertEqual(len({item["identity_id"] for item in browse["items"]}), 91)
            self.assertEqual(len(browse["items"]), 91)
            self.assertEqual(len({item["model_profile_id"] for item in browse["items"]}), 91)
            self.assertTrue(all(item["kind"] == "product" and item["model_compatible"]
                                and not item["combination_product"] for item in browse["items"]))
            human = [item for item in identities.structures.values()
                     if item["name_type"] in {"common_generic", "pubchem_title"}]
            self.assertEqual(len(human), 582)
            self.assertEqual(sum(bool(item["model_compatible"]) for item in human), 582)
            self.assertEqual(len(identities.products), 933)
            self.assertEqual(sum(bool(identities._product_item(item)["model_compatible"])
                                 for item in identities.products.values()), 384)
            for query in ("paracetamol", "acetaminophen", "aspirin"):
                with self.subTest(query=query):
                    with patch("ddi_platform.application.identity_catalog.canonicalize_smiles",
                               side_effect=lambda smiles: canonical_inputs.get(smiles, smiles)):
                        status, result = self.http_get("/medicines/search", {"q": query, "limit": 20, "offset": 0})
                    self.assertEqual(status, 200)
                    self.assertTrue(result["items"], f"No medicine result for {query}")
                    self.assertTrue(all(item["kind"] == "product" for item in result["items"]))
            with patch("ddi_platform.application.identity_catalog.canonicalize_smiles",
                       side_effect=lambda smiles: canonical_inputs.get(smiles, smiles)):
                paracetamol = self.http_get("/medicines/search", {"q": "paracetamol", "limit": 20, "offset": 0})[1]["items"][0]
                acetaminophen = self.http_get("/medicines/search", {"q": "acetaminophen", "limit": 20, "offset": 0})[1]["items"][0]
            self.assertEqual(paracetamol["identity_id"], acetaminophen["identity_id"])
        finally:
            (api.app.state.identity_catalog, api.app.state.medicine_store,
             api.app.state.catalog, api.app.state.name_resolver) = original


if __name__ == "__main__":
    unittest.main()
