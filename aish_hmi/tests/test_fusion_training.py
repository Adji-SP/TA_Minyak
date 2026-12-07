"""Exercise the experimental trainer, export, and runtime on synthetic paired fixtures."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from aish_hmi.models import CHANNELS, Models, MeasurementError, citroscan_features
from aish_hmi.train import train_fusion
from aish_hmi.vision import color_features, get_center_roi


class FusionTrainingTest(unittest.TestCase):
    def test_all_experiments_export_and_run_stacked_hybrid(self):
        with TemporaryDirectory() as directory, threadpool_limits(limits=1):
            root = Path(directory)
            rows = []
            blank = np.arange(1, 19, dtype=float) * 100
            last_frame = None
            for group in range(4):
                for sample in range(6):
                    label = "Research A" if sample % 2 else "Research B"
                    last_frame = np.full((32, 32, 3), (90 + group, 120 + sample, 140 + sample * 10), np.uint8)
                    image = root / f"{group}-{sample}.png"
                    self.assertTrue(cv2.imwrite(str(image), last_frame))
                    intensity = blank / (1.2 + sample * np.linspace(0.01, 0.3, len(blank)))
                    rows.append({
                        "sample_id": image.stem, "independent_group": f"Batch {group}",
                        "image_path": image.name, "color_label": label, "verified_target": label,
                        "ethanol_reference": sample * 5, "sensor_quality": .95,
                        **dict(zip(CHANNELS, intensity)),
                    })
            pairs = root / "paired.csv"
            pd.DataFrame(rows).to_csv(pairs, index=False)
            workbook = root / "calibration.xlsx"
            workbook.touch()
            out = root / "models"
            args = SimpleNamespace(pairs=pairs, calibration=workbook, sensor_schema="workbook",
                                   target="verified_target", approach="hybrid", classifier="stacking",
                                   roi_size=24, output=out)
            with patch("aish_hmi.train.spectral_data", return_value=(None, blank, None)):
                train_fusion(args)
            report = pd.read_csv(out / "fusion_comparison.csv")
            self.assertEqual(len(report), 15)
            self.assertEqual(set(report["approach"]), {"early", "late", "hybrid"})
            artifact = json.loads((out / "fusion.json").read_text(encoding="utf-8"))
            self.assertEqual(artifact["groups"], 4)
            self.assertEqual(artifact["classifier"], "stacking")
            prediction = Models(out, {"mode": "single"}).fuse(
                color_features(get_center_roi(last_frame, 24)[0]),
                {"features": rows[-1], "quality": rows[-1]["sensor_quality"]},
            )
            self.assertEqual(set(prediction["probabilities"]), {"Research A", "Research B"})
            self.assertAlmostEqual(sum(prediction["probabilities"].values()), 1)

    def test_citroscan_snv_sg_uses_configured_channels(self):
        config = {"snv_ddof": 1, "sg_window": 5, "sg_polyorder": 2, "sg_derivative": 0}
        x = np.arange(1, 19, dtype=float)
        result = citroscan_features(x, config)
        np.testing.assert_allclose(result[0], (x - x.mean()) / x.std(ddof=1))
        with self.assertRaises(MeasurementError):
            citroscan_features(np.ones(18), config)


if __name__ == "__main__":
    unittest.main()

