"""Focused tests for leakage-safe pharmacology feature preparation and encoding."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ddi_platform.pharmacology.text_encoder import (  # noqa: E402
    PharmacologyEncoder,
    clean_text,
    parse_cyp450,
)
from ddi_platform.training.pharmacology_data import (  # noqa: E402
    PharmacologyConfig,
    PharmacologyDataAdapter,
    SIDE_FIELD_COLUMNS,
)


def _row(indication_a: object, warning_a: object, cyp_a: object) -> dict[str, object]:
    return {
        "Indication_A": indication_a,
        "Warning_A": warning_a,
        "CYP450_Enzymes_A": cyp_a,
        "Indication_B": "respiratory treatment",
        "Warning_B": "monitor for adverse reactions",
        "CYP450_Enzymes_B": "CYP2D6",
    }


class PharmacologyEncoderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = PharmacologyConfig(max_text_features=1000, min_df=1)
        self.training_rows = [
            _row("Cardiac <b>condition</b>", "Monitor blood pressure", " CYP3A4, CYP2D6 "),
            _row("Pain management", "Avoid prolonged use", "CYP2D6; CYP2C9"),
            _row(None, None, None),
            _row(float("nan"), "".join(["very long warning "] * 900), "CYP2C9"),
        ]
        self.adapter = PharmacologyDataAdapter(self.config).fit(self.training_rows)

    def test_field_mapping(self) -> None:
        self.assertEqual(SIDE_FIELD_COLUMNS["A"], ("Indication_A", "Warning_A", "CYP450_Enzymes_A"))
        self.assertEqual(SIDE_FIELD_COLUMNS["B"], ("Indication_B", "Warning_B", "CYP450_Enzymes_B"))

    def test_text_cleaning_and_missing_values(self) -> None:
        self.assertEqual(clean_text("  use <b>with</b> care\n&amp; monitor "), "use with care & monitor")
        for value in (None, float("nan"), "", "  ", "NaN", "<NA>"):
            self.assertIsNone(clean_text(value))

    def test_long_warning_is_not_truncated(self) -> None:
        warning = "important " + ("monitor carefully " * 1200) + " final sentinel"
        row = _row("indication", warning, "CYP3A4")
        self.adapter.fit(self.training_rows + [row])
        self.assertIn("sentinel", self.adapter.vectorizers["warning"].vocabulary_)
        features = self.adapter.transform([row], "A")
        self.assertTrue(np.isfinite(features).all())

    def test_cyp450_parsing_and_determinism(self) -> None:
        self.assertEqual(parse_cyp450(" CYP3A4, CYP2D6 ; cyp3a4 "), ("cyp2d6", "cyp3a4"))
        self.assertEqual(parse_cyp450(""), ())
        self.assertEqual(parse_cyp450(None), ())
        first = self.adapter.transform(self.training_rows, "A")
        second = self.adapter.transform(self.training_rows, "A")
        np.testing.assert_array_equal(first, second)

    def test_unknown_and_missing_cyp_are_distinct(self) -> None:
        unknown = _row("known indication", "known warning", "CYP9999")
        missing = _row("known indication", "known warning", None)
        unknown_features = self.adapter.transform([unknown], "A")[0]
        missing_features = self.adapter.transform([missing], "A")[0]
        cyp_start = self.config.indication_dim + self.config.warning_dim
        unknown_index = self.config.cyp450_dim - 2
        missing_index = self.config.cyp450_dim - 1
        self.assertEqual(unknown_features[cyp_start + unknown_index], 1.0)
        self.assertEqual(unknown_features[cyp_start + missing_index], 0.0)
        self.assertEqual(missing_features[cyp_start + unknown_index], 0.0)
        self.assertEqual(missing_features[cyp_start + missing_index], 1.0)

    def test_missing_indicators_are_present(self) -> None:
        output = self.adapter.transform([self.training_rows[2]], "A")
        self.assertEqual(tuple(output.shape), (1, self.config.input_dim))
        np.testing.assert_array_equal(output[0, -3:], np.ones(3, dtype=np.float32))

    def test_fit_uses_training_only(self) -> None:
        validation = _row("validationonlyindicationtoken", "validationonlywarningtoken", "CYP9999")
        self.assertNotIn("validationonlyindicationtoken", self.adapter.vectorizers["indication"].vocabulary_)
        self.assertNotIn("validationonlywarningtoken", self.adapter.vectorizers["warning"].vocabulary_)
        self.assertNotIn("cyp9999", self.adapter.cyp_vocabulary)
        self.adapter.transform([validation], "A")

    def test_encoder_output_shape_finite_and_cpu_forward(self) -> None:
        features = self.adapter.transform(self.training_rows, "A")
        encoder = PharmacologyEncoder(input_dim=self.config.input_dim).cpu().eval()
        with torch.inference_mode():
            output = encoder(torch.from_numpy(features))
        self.assertEqual(tuple(output.shape), (len(self.training_rows), 128))
        self.assertEqual(output.device.type, "cpu")
        self.assertTrue(torch.isfinite(output).all().item())

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_forward(self) -> None:
        features = self.adapter.transform(self.training_rows, "B")
        device = torch.device("cuda")
        encoder = PharmacologyEncoder(input_dim=self.config.input_dim).to(device).eval()
        with torch.inference_mode():
            output = encoder(torch.from_numpy(features).to(device))
        self.assertEqual(tuple(output.shape), (len(self.training_rows), 128))
        self.assertEqual(output.device.type, "cuda")
        self.assertTrue(torch.isfinite(output).all().item())

    def test_transform_before_fit_and_invalid_side_fail_clearly(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "fitted"):
            PharmacologyDataAdapter().transform(self.training_rows, "A")
        with self.assertRaisesRegex(ValueError, "side must"):
            self.adapter.transform(self.training_rows, "C")

    def test_config_loads_requested_dimensions(self) -> None:
        config = PharmacologyConfig.from_toml()
        self.assertEqual((config.indication_dim, config.warning_dim, config.cyp450_dim), (32, 64, 16))
        self.assertEqual(config.embedding_dim, 128)


if __name__ == "__main__":
    unittest.main()
