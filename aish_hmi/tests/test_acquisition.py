import csv
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from aish_hmi.acquisition import AcquisitionIdentity, AcquisitionRunner, BatchSettings, RAW_SENSOR_VERSION, SensorSettings
from aish_hmi.citroscan import collect_raw, serve
from aish_hmi.models import CHANNELS, CITROSCAN_SCHEMA, CITROSCAN_UNITS, MeasurementError
from aish_hmi.samples import JsonSensorAdapter
from aish_hmi.vision import CameraFrame, utcnow


class RawAcquisitionTest(unittest.TestCase):
    def settings(self, mode="both"):
        return BatchSettings(mode, "RESEARCH-SAMPLE", 2, 0, 0, 24, 16, SensorSettings(16, 49, 0))

    def test_writes_exact_frame_roi_and_sensor_channels(self):
        frame = np.arange(40 * 60 * 3, dtype=np.uint8).reshape(40, 60, 3)
        camera = SimpleNamespace(snapshot=lambda: CameraFrame(frame, utcnow(), time.monotonic(), {}))
        readings = dict(zip(CHANNELS, range(len(CHANNELS))))

        def acquire(sample, settings, cancel):
            self.assertEqual(settings, SensorSettings(16, 49, 0))
            return {"sample_id": sample.sample_id, "measurement_cycle": sample.measurement_cycle,
                    "timestamp": utcnow().isoformat(), "features": readings, "source_version": "fixture",
                    "acquisition_settings": {"gain": 16, "cycles": 49, "stabilization_seconds": 0}}

        with TemporaryDirectory() as temp:
            runner = AcquisitionRunner(Path(temp), camera, SimpleNamespace(acquire_raw=acquire))
            folder, metadata = runner.run(self.settings(), threading.Event())
            self.assertEqual(metadata["status"], "complete")
            self.assertEqual(metadata["completed"], 2)
            self.assertEqual(json.loads((folder / "metadata.json").read_text())["settings"]["sample_label"],
                             "RESEARCH-SAMPLE")
            with (folder / "samples.csv").open(newline="") as file:
                rows = list(csv.DictReader(file))
            for row in rows:
                self.assertEqual(row["status"], "complete")
                self.assertEqual(json.loads(row["roi_bounds"]), [18, 12, 42, 28])
                np.testing.assert_array_equal(cv2.imread(str(folder / row["frame"])), frame)
                np.testing.assert_array_equal(cv2.imread(str(folder / row["roi_image"])), frame[12:28, 18:42])
                self.assertEqual({key: int(row[key]) for key in CHANNELS}, readings)
                self.assertEqual(row["sensor_gain"], "16")

    def test_modes_cancel_and_rejected_reading(self):
        frame = np.zeros((40, 60, 3), dtype=np.uint8)
        camera = SimpleNamespace(snapshot=lambda: CameraFrame(frame, utcnow(), time.monotonic(), {}))
        with TemporaryDirectory() as temp:
            runner = AcquisitionRunner(Path(temp), camera, None)
            _, summary = runner.run(self.settings("camera"), threading.Event())
            self.assertEqual(summary["completed"], 2)
            folder, summary = runner.run(self.settings("both"), threading.Event())
            self.assertEqual(summary["status"], "error")
            self.assertTrue((folder / "frames" / "0001.png").is_file())
            stop = threading.Event()
            stop.set()
            _, summary = runner.run(self.settings(), stop)
            self.assertEqual(summary["status"], "cancelled")
            self.assertEqual(summary["completed"], 0)
            sensor = SimpleNamespace(acquire_raw=lambda *_: {"sample_id": "old", "measurement_cycle": "0001"})
            folder, summary = AcquisitionRunner(Path(temp), None, sensor).run(self.settings("sensor"), threading.Event())
            self.assertEqual(summary["status"], "error")
            self.assertIn("lain", summary["error"])
            self.assertFalse((folder / "frames").exists())

    def test_sensor_readback_restores_production_settings_even_on_failure(self):
        class Sensor:
            kConfig, kIntegrationTime, kConfigGainMask, kConfigGainShift, kAS72651Nir = 4, 5, 48, 4, 0
            gain, cycles, ready = 3, 49, True

            def select_device(self, _):
                pass

            def virtual_read_register(self, register):
                return self.gain << 4 if register == self.kConfig else self.cycles

            def set_gain(self, gain):
                self.gain = gain

            def set_integration_cycles(self, cycles):
                self.cycles = cycles

            def take_measurements(self):
                self.settings_at_capture = (self.gain, self.cycles)

            def data_available(self):
                return self.ready

            def get_calibrated_a(self):
                return 12.5

        sensor = Sensor()
        lights = []
        driver = SimpleNamespace(sensor=sensor, inisialisasi=lambda: None, KANAL=[("a", 410)],
                                 led_on=lambda: lights.append(True), led_off=lambda: lights.append(False))
        settings = SensorSettings(3.7, 80, 0)
        values, _ = collect_raw(driver, settings, threading.Event())
        self.assertEqual(values, [12.5])
        self.assertEqual(sensor.settings_at_capture, (1, 80))
        self.assertEqual((sensor.gain, sensor.cycles), (3, 49))
        sensor.ready = False
        with self.assertRaises(MeasurementError):
            collect_raw(driver, settings, threading.Event())
        self.assertEqual((sensor.gain, sensor.cycles), (3, 49))
        self.assertEqual(lights, [True, False, True, False])

    def test_bridge_answers_raw_request_without_a_plsr_model(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "sensor_etanol.py").write_text("# Driver fixture")
            mailbox = root / "requests_fixture"
            shutdown = threading.Event()
            args = SimpleNamespace(started_at=utcnow().isoformat(), model_dir=None, sensor_module_dir=root,
                                   mailbox=mailbox, timeout_seconds=3)
            driver = SimpleNamespace(NM=[int(channel[1:]) for channel in CHANNELS])
            adapter = JsonSensorAdapter(mailbox, {"timeout_seconds": 3, "max_age_seconds": 3},
                                        schema=CITROSCAN_SCHEMA, units=CITROSCAN_UNITS)
            with (patch.dict(sys.modules, {"sensor_etanol": driver}),
                  patch("aish_hmi.citroscan.collect_raw", side_effect=lambda *_: (list(range(18)), utcnow())),
                  patch("aish_hmi.citroscan.production_pipeline", side_effect=AssertionError("Raw used PLSR"))):
                worker = threading.Thread(target=serve, args=(args, shutdown))
                worker.start()
                try:
                    sample = AcquisitionIdentity("raw-fixture", "0001", utcnow().isoformat())
                    settings = {"gain": 16, "cycles": 49, "stabilization_seconds": 0}
                    reading = adapter.acquire(sample, RAW_SENSOR_VERSION, shutdown, acquisition_settings=settings)
                    self.assertEqual(reading["sample_id"], sample.sample_id)
                    self.assertEqual(reading["acquisition_settings"], settings)
                    self.assertEqual(list(reading["features"].values()), list(range(18)))
                    self.assertNotIn("plsr", reading)
                finally:
                    shutdown.set()
                    worker.join(3)
                    if str(root) in sys.path:
                        sys.path.remove(str(root))
