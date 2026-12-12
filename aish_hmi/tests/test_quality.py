import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from aish_hmi.color_space import LINEAR_CHROMA, REFERENCE_LAB, research_features
from aish_hmi.fusion_validation import physical
from aish_hmi.quality import AcceptanceCriteria, decision_level_fusion, evaluate_quality


class QualityTest(unittest.TestCase):
    def setUp(self):
        self.color = {"sample_id": "S001", "measurement_cycle": "001", "timestamp": "2026-01-01T10:00:00Z",
                      "valid": True, "predicted_class": 0, "predicted_label": "Kuning Pucat",
                      "rgb": [207, 207, 162], "cielab": [82.1, -7.3, 22.4], "probabilities": [0.8, 0.2]}
        self.ethanol = {
            "sample_id": "S001", "measurement_cycle": "001", "timestamp": "2026-01-01T10:00:03Z",
            "measurement_timestamp": "2026-01-01T10:00:02Z", "valid": True, "ethanol_percentage": 5.0,
        }
        self.policy = AcceptanceCriteria("TEST-only", (0,), 5, "le")

    def outcome(self, color, ethanol, policy, **settings):
        result = evaluate_quality("S001", "001", "2026-01-01T10:00:04Z", color, ethanol, policy, **settings)
        return result["final_result"] or result["measurement_status"]

    def test_truth_table(self):
        for color, ethanol, expected in (
            (True, True, "LAYAK"), (True, False, "TIDAK LAYAK"),
            (False, True, "TIDAK LAYAK"), (False, False, "TIDAK LAYAK"),
        ):
            with self.subTest(color=color, ethanol=ethanol):
                self.assertEqual(decision_level_fusion(color, ethanol), expected)
                reading = {**self.ethanol, "ethanol_percentage": 4 if ethanol else 6}
                prediction = self.color if color else {**self.color, "predicted_class": 1,
                    "predicted_label": "Kuning Kecoklatan", "probabilities": [0.2, 0.8]}
                self.assertEqual(self.outcome(prediction, reading, self.policy), expected)

    def test_guards_and_threshold(self):
        c, e, p = self.color, self.ethanol, self.policy
        self.assertEqual(self.outcome(c, e, p), "LAYAK")
        self.assertEqual(self.outcome(c, e, AcceptanceCriteria("TEST-only", (0,), 5, "lt")), "TIDAK LAYAK")
        self.assertEqual(self.outcome(c, e, None), "CONFIGURATION_REQUIRED")
        self.assertEqual(self.outcome(c, None, p), "INCOMPLETE")
        self.assertEqual(self.outcome(None, e, p), "INCOMPLETE")
        for identity in ({"sample_id": "S002"}, {"measurement_cycle": "002"}):
            self.assertEqual(self.outcome(c, {**e, **identity}, p), "SAMPLE_MISMATCH")
        for invalid in ({"valid": False}, {"ethanol_percentage": float("nan")},
                        {"measurement_timestamp": "2026-01-01T09:59:59Z"}):
            self.assertEqual(self.outcome(c, {**e, **invalid}, p), "MEASUREMENT_ERROR")
        for invalid in ({"rgb": [300, 207, 162]}, {"probabilities": [0.1, 0.2]}, {"predicted_label": "Unknown"}):
            self.assertEqual(self.outcome({**c, **invalid}, e, p), "MEASUREMENT_ERROR")

    def test_reading_freshness_and_confidence_boundary(self):
        c, e = self.color, self.ethanol
        p = AcceptanceCriteria.parse({"version": "TEST-only", "accepted_color_classes": [0],
                                      "maximum_ethanol_percentage": 5, "minimum_color_confidence": .8})
        self.assertEqual(self.outcome(c, e, p, max_age_seconds=4), "LAYAK")
        self.assertEqual(self.outcome(c, e, p, max_age_seconds=3), "MEASUREMENT_ERROR")
        self.assertEqual(self.outcome(None, e, p, max_age_seconds=.5), "MEASUREMENT_ERROR")
        low_confidence = {**c, "probabilities": [0.799, 0.201]}
        self.assertEqual(self.outcome(low_confidence, e, p), "TIDAK LAYAK")
        result = evaluate_quality("S001", "001", "2026-01-01T10:00:04Z", c, e, p)
        self.assertEqual(result["measurement_status"], "COMPLETE")
        self.assertEqual(result["fusion_method"], "Decision-Level Fusion")
        self.assertEqual(result["color_confidence"], 0.8)
        self.assertEqual((result["color_status"], result["ethanol_status"]), ("PASS", "PASS"))

    def test_workbook_lab_and_black(self):
        expected = [82.1093958614248, -7.32693751880065, 22.4437917594715]
        data = research_features([[207, 207, 162], [0, 0, 0]])
        np.testing.assert_allclose([data[name][0] for name in REFERENCE_LAB], expected, atol=1e-12)
        np.testing.assert_array_equal([data[name][1] for name in LINEAR_CHROMA], [0, 0, 0])

    def test_physical_metrics_use_independent_labels_and_exclude_mismatches(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            records = root / "samples"
            records.mkdir()
            for i, concentration in enumerate((4.0, 6.0, 4.0), 1):
                identity = {"sample_id": f"S{i:03d}", "measurement_cycle": f"{i:03d}"}
                color = {**self.color, **identity}
                ethanol = {**self.ethanol, **identity, "ethanol_percentage": concentration}
                qc = evaluate_quality(*identity.values(), "2026-01-01T10:00:04Z", color, ethanol, self.policy)
                if i == 3:
                    ethanol["measurement_cycle"] = "999"
                record = {**identity, "color": color, "ethanol": ethanol, "qc": qc}
                (records / f"S{i:03d}.json").write_text(json.dumps(record))
            references = root / "independent.csv"
            references.write_text("sample_id,measurement_cycle,reference_ethanol_percentage,reference_qc_label\n"
                                  "S001,001,3,LAYAK\nS002,002,8,LAYAK\nS003,003,4,LAYAK\n")
            report = physical(SimpleNamespace(records=records, references=references, output=root))
            self.assertEqual(report["qc_pairs_scored"], 2)
            self.assertEqual(report["qc_metrics"]["accuracy"], .5)
            self.assertEqual(report["qc_metrics"]["confusion_matrix"], [[0, 0], [1, 1]])
            self.assertEqual(report["ethanol_pairs_scored"], 2)
            self.assertEqual(report["ethanol_metrics"]["mae_pp"], 1.5)
