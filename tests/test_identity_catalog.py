from pathlib import Path
import unittest
import csv
from types import SimpleNamespace
from unittest.mock import patch

from ddi_platform.application.identity_catalog import IdentityCatalog


ROOT = Path(__file__).resolve().parents[1]


def build_catalog():
    inventory = ROOT / "reports/ingredient_brand_mapping_20261112/dataset_structure_inventory.csv"
    master_path = ROOT / "reports/ingredient_brand_mapping_20261112/master_ingredient_list.csv"
    with inventory.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    with master_path.open(encoding="utf-8-sig", newline="") as handle:
        master_rows = list(csv.DictReader(handle))
    cache_path = ROOT / "artifacts/cache/pubchem_names.json"
    cache = __import__("json").loads(cache_path.read_text(encoding="utf-8"))
    canonical_map = {}
    profiles = {}
    for row in rows:
        canonical_map[row["canonical_isomeric_smiles"]] = row["canonical_isomeric_smiles"]
        profiles[row["model_profile_id"]] = SimpleNamespace(
            drug_id=row["model_profile_id"], smiles=row["canonical_isomeric_smiles"]
        )
    for row in master_rows:
        sid = row["ingredient_id"]
        inventory_row = next(entry for entry in rows if entry["ingredient_id"] == sid)
        canonical_map[row["dataset_smiles"]] = inventory_row["canonical_isomeric_smiles"]
        cache_entry = cache.get(inventory_row["canonical_isomeric_smiles"], {})
        if cache_entry.get("verified_smiles"):
            canonical_map[cache_entry["verified_smiles"]] = inventory_row["canonical_isomeric_smiles"]
    canonicalize = lambda value: canonical_map.get(value, value)
    fake_catalog = SimpleNamespace(by_id=profiles)
    with patch("ddi_platform.application.identity_catalog.canonicalize_smiles", side_effect=canonicalize):
        return IdentityCatalog(ROOT / "reports/ingredient_brand_mapping_20261112", fake_catalog)


class IdentityCatalogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.identities = build_catalog()

    def test_salt_search_exposes_all_983_structures_with_pagination(self):
        first = self.identities.search("salt", limit=100, offset=0)
        later = self.identities.search("salt", limit=100, offset=800)
        self.assertEqual(first["total"], 983)
        self.assertEqual(len(first["items"]), 100)
        self.assertEqual(len(later["items"]), 100)
        self.assertNotEqual(first["items"][0]["identity_id"], later["items"][0]["identity_id"])
        self.assertTrue(first["items"][0]["canonical_name"])

    def test_salt_results_are_alphabetical_across_paginated_pages(self):
        pages = [self.identities.search("salt", limit=100, offset=offset)["items"]
                 for offset in range(0, 983, 100)]
        results = [item for page in pages for item in page]
        self.assertEqual(len(results), 983)
        self.assertEqual(len({item["identity_id"] for item in results}), 983)
        human = [item for item in results if item["name_type"] in {"common_generic", "pubchem_title"}]
        systematic = [item for item in results if item["pubchem_resolved"] and item not in human]
        unresolved = [item for item in results if not item["pubchem_resolved"]]
        self.assertEqual((len(human), len(systematic), len(unresolved)), (582, 391, 10))
        self.assertEqual(results, human + systematic + unresolved)
        for group in (human, systematic, unresolved):
            self.assertEqual([item["display_name"].casefold() for item in group],
                             sorted(item["display_name"].casefold() for item in group))
        self.assertEqual([item["display_name"].casefold() for item in unresolved],
                         sorted(item["display_name"].casefold() for item in unresolved))

    def test_all_973_master_pubchem_names_are_joined_and_ten_are_unresolved(self):
        self.assertEqual(len(self.identities.structures), 983)
        named = [item for item in self.identities.structures.values() if item["canonical_name"]]
        unresolved = [item for item in self.identities.structures.values() if not item["canonical_name"]]
        self.assertEqual(len(named), 973)
        self.assertEqual(len(unresolved), 10)
        self.assertEqual(len({item["structure_id"] for item in self.identities.structures.values()}), 983)
        self.assertTrue(all(item["display_name"].startswith("Chemical identity unavailable — Dataset Structure ") for item in unresolved))
        with (ROOT / "reports/ingredient_brand_mapping_20261112/master_ingredient_list.csv").open(encoding="utf-8-sig", newline="") as handle:
            master = {row["ingredient_id"]: row for row in csv.DictReader(handle)}
        for item in named:
            source = master[item["structure_id"]]
            self.assertEqual(item["pubchem_cid"], int(source["pubchem_cid"]))
            self.assertEqual(item["iupac_name"], source["verified_canonical_name"])
            self.assertEqual(item["synonyms"], [part.strip() for part in source["chemical_synonyms"].split(" | ") if part.strip()])

    def test_saved_pubchem_display_names_are_preferred_and_searchable_with_iupac(self):
        human_named = [item for item in self.identities.structures.values()
                       if item["name_type"] in {"common_generic", "pubchem_title"}]
        self.assertEqual(len(human_named), 582)
        self.assertEqual(sum(item["pubchem_cache_matched"] for item in self.identities.structures.values()), 969)
        self.assertEqual(sum(item["name_type"] == "iupac_name" for item in self.identities.structures.values()), 391)
        self.assertEqual(sum(not item["pubchem_resolved"] for item in self.identities.structures.values()), 10)
        self.assertEqual(sum(not item["pubchem_cache_matched"] and item["name_type"] in {"common_generic", "pubchem_title"}
                             for item in self.identities.structures.values()), 1)
        self.assertEqual(self.identities.detail("structure:dataset-structure-f99cb62860a4")["display_name"], "Erlotinib")
        for item in human_named:
            self.assertTrue(item["display_name_source"].startswith("PubChem"))
            self.assertTrue(item["pubchem_cache_matched"] or item["display_name_source"] == "PubChem synonym (INN)")

        erlotinib = self.identities.detail("structure:dataset-structure-f99cb62860a4")
        by_common_name = self.identities.search("salt", erlotinib["display_name"], limit=983)
        by_iupac = self.identities.search("salt", erlotinib["iupac_name"], limit=983)
        self.assertIn(erlotinib["identity_id"], {item["identity_id"] for item in by_common_name["items"]})
        self.assertIn(erlotinib["identity_id"], {item["identity_id"] for item in by_iupac["items"]})

        # The human-readable preference is confined to salt mode; medicine
        # mode retains its prior chemical display behavior.
        medicine_results = self.identities.search("medicine", erlotinib["iupac_name"], limit=100)["items"]
        chemical_result = next(item for item in medicine_results if item["identity_id"] == erlotinib["identity_id"])
        self.assertEqual(chemical_result["display_name"], erlotinib["iupac_name"])

    def test_name_choice_does_not_change_smiles_or_profile_mapping(self):
        inventory_path = ROOT / "reports/ingredient_brand_mapping_20261112/dataset_structure_inventory.csv"
        with inventory_path.open(encoding="utf-8-sig", newline="") as handle:
            inventory = {row["ingredient_id"]: row for row in csv.DictReader(handle)}
        for structure_id, item in self.identities.structures.items():
            source = inventory[structure_id]
            profile = self.identities.catalog.by_id[source["model_profile_id"]]
            self.assertEqual(item["model_profile_id"], source["model_profile_id"])
            self.assertEqual(item["smiles"], profile.smiles)
            self.assertTrue(item["model_profile_exact_match"])

    def test_pubchem_verified_and_unresolved_structure_names_are_distinguished(self):
        resolved = self.identities.detail("structure:dataset-structure-6cf2d0165b21")
        self.assertTrue(resolved["pubchem_resolved"])
        self.assertEqual(resolved["canonical_name"], "1-chloro-3-ethylpent-1-en-4-yn-3-ol")
        self.assertEqual(resolved["pubchem_cid"], 3281)
        self.assertEqual(resolved["smiles"], self.identities.catalog.by_id[resolved["model_profile_id"]].smiles)
        unresolved_id = next(key for key, item in self.identities.structures.items() if not item["pubchem_resolved"])
        unresolved = self.identities.detail(f"structure:{unresolved_id}")
        self.assertTrue(unresolved["display_name"].startswith("Chemical identity unavailable — Dataset Structure "))
        self.assertIsNone(unresolved["canonical_name"])


    def test_salt_search_matches_iupac_synonym_and_original_identifier(self):
        self.assertGreaterEqual(self.identities.search("salt", "ethylpent-1-en", limit=10)["total"], 1)
        self.assertEqual(self.identities.search("salt", "FE22854", limit=10)["total"], 1)
        self.assertEqual(self.identities.search("salt", "dataset-structure-6cf2d0165b21", limit=10)["total"], 1)


    def test_medicine_search_separates_pubchem_chemical_identity_and_verified_products(self):
        chemicals = self.identities.search("medicine", "1-chloro-3-ethylpent", limit=10)["items"]
        self.assertTrue(chemicals)
        self.assertEqual(chemicals[0]["medicine_label"], "Chemical identity verified — product mapping unavailable")
        products = self.identities.search("medicine", "Jantoven", limit=20)["items"]
        self.assertTrue(products)
        self.assertTrue(any("Jantoven" in item["brand_names"] and item["product_relationship"]["rxcui"] for item in products))


    def test_missing_pharmacology_does_not_block_exact_profile_and_combination_is_rejected(self):
        missing_profile = self.identities.detail("structure:dataset-structure-6cf2d0165b21")
        self.assertFalse(missing_profile["model_required_fields_complete"])
        self.assertTrue(missing_profile["model_profile_exact_match"])
        other = next(item for item in self.identities.structures.values()
                     if item["model_profile_id"] != missing_profile["model_profile_id"])
        result = self.identities.compatibility(missing_profile["identity_id"], other["identity_id"])
        self.assertTrue(result["compatible"])
        combo = next((item for item in self.identities.products.values() if item["combination_product"]), None)
        if combo:
            self.assertFalse(self.identities.detail(combo["identity_id"])["model_compatible"])

    def test_genuinely_unresolved_profile_is_rejected(self):
        identity_id = "structure:dataset-structure-6cf2d0165b21"
        item = self.identities.structures["dataset-structure-6cf2d0165b21"]
        previous = item.copy()
        try:
            item["model_profile_id"] = None
            item["model_profile_exact_match"] = False
            item["model_compatible"] = False
            item["compatibility_reason"] = "No exact stereochemistry-preserving model profile exists for this structure."
            result = self.identities.compatibility(identity_id, "structure:dataset-structure-7eb50ebfc79c")
            self.assertFalse(result["compatible"])
            self.assertIn("exact model profiles", result["reason"])
        finally:
            item.update(previous)


    def test_duplicate_structure_is_rejected_even_when_two_identity_records_are_used(self):
        structure = next(item for item in self.identities.structures.values() if item["model_compatible"])
        result = self.identities.compatibility(f"structure:{structure['structure_id']}", f"structure:{structure['structure_id']}")
        self.assertFalse(result["compatible"])
        self.assertIn("different", result["reason"])


if __name__ == "__main__":
    unittest.main()
