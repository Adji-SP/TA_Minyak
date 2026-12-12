import csv
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import time
from types import SimpleNamespace
import tkinter as tk
import unittest

import cv2
import numpy as np
from threadpoolctl import threadpool_limits

from aish_hmi.hmi import HMI, load_config
from aish_hmi.measurement import MeasurementEngine
from aish_hmi.models import CHANNELS, MeasurementError, Models, SENSOR_SCHEMA
from aish_hmi.samples import JsonSensorAdapter, SampleStore, atomic_write, json_bytes
from aish_hmi.vision import Camera, CameraFrame, color_features, utcnow

BASELINE = Path(__file__).resolve().parents[1] / "models"
# A recorded AS7265x spectrum from Gabungan, S1-A, Pengukuran Ke- 1.
SPECTRUM = (
    970.171020507812, 249.95361328125, 152.519302368164, 123.973503112792,
    75.5546722412109, 81.2936477661132, 63.1081008911132, 103.386459350585,
    277.479187011718, 197.528610229492, 114.13874053955, 22.8462162017822,
    71.4129486083985, 32.3088111877441, 45.9332313537597, 385.511169433593,
    108.660820007324, 6927.39599609375,
)


def frame():
    return np.full((480, 640, 3), (151, 197, 201), np.uint8)


def snapshot():
    return CameraFrame(frame(), utcnow(), time.monotonic(), {"exposure": {"readback_matches": False}})


def response(request, **overrides):
    return {**request, "timestamp": utcnow().isoformat(), "source_version": "test-source-v1",
            "features": dict(zip(CHANNELS, SPECTRUM)), "valid": True, "quality": 0.85, **overrides}


def wait_for(predicate, pump=lambda: None, timeout=4):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        pump()
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError("Condition did not become true")


class IntegrationTest(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name)
        self.config = load_config(None)
        self.config["sensor"].update(timeout_seconds=1, max_age_seconds=1)
        self.config["qc"].update(version="fixture", accepted_color_classes=[0, 1],
                                 ethanol_threshold=45, ethanol_operator="le")
        self.models = Models(BASELINE, self.config["color"])
        self.store = SampleStore(self.path)
        self.transport = JsonSensorAdapter(self.path / "sensor", self.config["sensor"])
        self.stop = threading.Event()
        self.engine = MeasurementEngine(self.config, self.models, self.store, self.transport, self.stop)
        self.limits = threadpool_limits(limits=1)
        self.addCleanup(self.limits.restore_original_limits)

    def send_response(self, sample_id, **overrides):
        requests = self.transport.directory / "requests"
        def matching():
            return [path for path in requests.glob("*.json")
                    if json.loads(path.read_text(encoding="utf-8"))["sample_id"] == sample_id]

        wait_for(matching)
        path = max(matching(), key=lambda p: p.stat().st_mtime_ns)
        request = json.loads(path.read_text(encoding="utf-8"))
        atomic_write(self.transport.directory / "responses" / path.name, json_bytes(response(request, **overrides)))
        return request

    def test_tk_touch_navigation_and_measurement(self):
        try:
            root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(str(exc))
        root.withdraw()
        camera = SimpleNamespace(start=lambda: None, snapshot=snapshot, close=lambda: None)
        ui = HMI(root, self.config, self.models, camera, self.engine, self.stop)
        self.addCleanup(ui.close)
        self.assertEqual(ui.update_hasil_multimodal()[0], "Menunggu pengukuran")

        def touch(x, y):
            ui.handle_click(SimpleNamespace(x=x, y=y))

        touch(400, 296)
        touch(400, 151)
        ui.update_camera()
        self.assertTrue(ui.canvas.find_withtag("preview"))
        self.assertEqual((ui.photo.width(), ui.photo.height()), (222, 222))
        touch(95, 423)  # Capture icon in the supplied WARNA artwork
        self.assertEqual(ui.update_hasil_multimodal()[0], "Pengukuran berlangsung")
        wait_for(lambda: ui.sample is not None, root.update)
        sample_id = ui.sample.sample_id
        self.assertEqual(ui.sample.roi, (195, 115, 445, 365))
        np.testing.assert_array_equal(ui.captured_roi(), frame()[115:365, 195:445])
        self.assertGreater(ui.sample.color["selected"]["probability"], 0)
        stored_frame = cv2.imread(str(self.path / ui.sample.image))
        self.assertTrue(np.array_equal(stored_frame, frame()))
        touch(52, 42)
        touch(420, 230)
        request = self.send_response(sample_id)
        self.assertEqual(request["sample_id"], sample_id)
        self.assertEqual(request["measurement_cycle"], ui.sample.measurement_cycle)
        wait_for(lambda: ui.pending is None, root.update)
        self.assertIsNotNone(ui.sample.ethanol, ui.sample.ethanol_error)
        self.assertEqual(ui.sample.validity, "valid")
        touch(52, 42)
        touch(455, 310)
        self.assertEqual(ui.page, "multimodal")
        self.assertEqual((ui.photo.width(), ui.photo.height()), (223, 223))
        self.assertEqual(ui.update_hasil_multimodal()[0], "LAYAK")
        touch(80, 424)
        wait_for(lambda: ui.pending is None, root.update)
        with (self.path / "data" / "hasil_multimodal.csv").open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([r["ID_Sampel"] for r in rows], [sample_id])
        self.assertTrue((self.path / rows[0]["File_Gambar"]).exists())
        saved = json.loads((self.path / rows[0]["File_Metadata"]).read_text())
        self.assertEqual(saved["qc"]["criteria_version"], "fixture")
        self.assertEqual(saved["qc"]["measurement_cycle"], request["measurement_cycle"])
        self.assertEqual(saved["qc"]["measurement_status"], "COMPLETE")
        self.assertEqual(saved["qc"]["final_result"], "LAYAK")
        self.assertAlmostEqual(sum(saved["color"]["probabilities"]), 1)
        self.assertEqual(rows[0]["Hasil_QC"], "LAYAK")
        touch(52, 42)
        touch(400, 410)
        self.assertEqual(ui.page, "profile")
        touch(52, 42)
        touch(400, 151)
        self.assertEqual(ui.sample.sample_id, sample_id)
        touch(95, 423)
        wait_for(lambda: ui.sample and ui.sample.sample_id != sample_id, root.update)
        self.assertIsNone(ui.sample.ethanol)
        self.assertIsNone(ui.sample.fusion)
        self.assertGreater(int(ui.sample.sample_id[1:]), int(sample_id[1:]))
        self.send_response(ui.sample.sample_id)
        wait_for(lambda: ui.pending is None, root.update)

    def test_sensor_rejects_mismatch_invalid_stale_and_missing(self):
        started = utcnow() - timedelta(milliseconds=100)
        request = {"sample_id": "S001", "measurement_cycle": "001", "request_id": "new", "schema": SENSOR_SCHEMA,
                   "units": "intensity", "calibration_version": "ethanol-test"}
        bad = (
            {"sample_id": "S000"}, {"measurement_cycle": "old"}, {"request_id": "old"}, {"units": "unknown"},
            {"timestamp": (started - timedelta(seconds=10)).isoformat()}, {"valid": False},
            {"timestamp": "2026-01-01T10:00:00"}, {"features": {}},
            {"quality": float("nan")}, {"source_version": ""},
        )
        for fields in bad:
            with self.subTest(fields=fields), self.assertRaises(MeasurementError):
                self.transport.validate(response(request, **fields), request, started)
        sample = self.engine.capture(snapshot())
        self.config["sensor"]["timeout_seconds"] = 0.05
        invalid = self.engine.measure_ethanol(sample)
        self.assertEqual(invalid.validity, "invalid_sensor_or_model")
        self.assertFalse(invalid.ethanol["valid"])
        self.assertIsNone(invalid.ethanol["ethanol_percentage"])
        self.assertIsNone(invalid.fusion)

    def test_acquisition_page_saves_camera_batch_without_a_qc_record(self):
        try:
            root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(str(exc))
        root.withdraw()
        camera = SimpleNamespace(start=lambda: None, snapshot=snapshot, close=lambda: None)
        ui = HMI(root, self.config, self.models, camera, self.engine, self.stop)
        self.addCleanup(ui.close)
        for x, y in ((400, 296), (730, 326)):
            ui.handle_click(SimpleNamespace(x=x, y=y))
        self.assertEqual(ui.page, "acquisition")
        ui.acquisition_form.fields["count"].set("1")
        ui.acquisition_form.fields["width"].set("140")
        ui.acquisition_form.fields["height"].set("120")
        ui.acquisition_form.start.invoke()
        self.assertIsNotNone(ui.acquisition_stop)
        wait_for(lambda: ui.acquisition_stop is None, root.update)
        records = list((self.path / "acquisition").glob("*/roi/0001.png"))
        self.assertEqual(len(records), 1)
        self.assertEqual(cv2.imread(str(records[0])).shape[:2], (120, 140))
        self.assertIsNone(ui.sample)
        self.assertEqual(list((self.path / "data" / "samples").glob("*.json")), [])

    def test_automatic_runs_save_distinct_pairs_and_stop_during_interval(self):
        try:
            root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(str(exc))
        camera = SimpleNamespace(start=lambda: None, snapshot=snapshot, close=lambda: None)
        ui = HMI(root, self.config, self.models, camera, self.engine, self.stop)
        self.addCleanup(ui.executor.shutdown, wait=True, cancel_futures=True)
        self.addCleanup(ui.close)

        def start_run(page, count, interval):
            ui.show(page)
            ui.handle_click(SimpleNamespace(x=176, y=42))
            for entry, value in zip(ui.run_entries, (count, 0, interval)):
                entry.delete(0, tk.END)
                entry.insert(0, str(value))
            ui.run_start_button.invoke()
            self.assertIsNotNone(ui.run_stop)

        start_run("multimodal", 2, 0)
        first = self.send_response("S001")
        second = self.send_response("S002")
        self.assertNotEqual(first["measurement_cycle"], second["measurement_cycle"])
        wait_for(lambda: ui.run_stop is None, root.update)
        self.assertEqual(ui.sample.sample_id, "S002")
        self.assertEqual(ui.update_hasil_multimodal()[0], "LAYAK")
        paired_run, = (self.path / "measurement-runs").iterdir()
        with (paired_run / "results.csv").open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([row["sample_id"] for row in rows], ["S001", "S002"])
        self.assertEqual([row["measurement_cycle"] for row in rows],
                         [first["measurement_cycle"], second["measurement_cycle"]])
        self.assertTrue(all(row["qc_decision"] == "LAYAK" and row["sensor_at"] for row in rows))
        self.assertTrue(all((self.path / row["image"]).is_file() for row in rows))
        self.assertTrue((self.path / "data" / "hasil_multimodal.csv").is_file())
        report = paired_run / "laporan.html"
        self.assertEqual(ui.run_report_path, report)
        self.assertEqual(ui.run_report_button["state"], "normal")
        html = report.read_text(encoding="utf-8")
        self.assertIn("100.0% dari 2 keputusan", html)
        self.assertEqual(html.count("data:image/jpeg;base64,"), 2)
        for text in ("Siklus 2 · S002", "Intensitas tercatat", "Masukan PLSR", "Bobot aktual", "fixture"):
            self.assertIn(text, html)
        snapshot_path = paired_run / "observations.jsonl"
        snapshots = [json.loads(line) for line in snapshot_path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(tuple(snapshots[0]["sample"]["reading"]["features"].values()), SPECTRUM)
        ui.close_run_controls()

        start_run("warna", 0, 30)
        wait_for(lambda: ui.sample.sample_id == "S003", root.update)
        ui.run_stop_button.invoke()
        wait_for(lambda: ui.run_stop is None, root.update)
        color_run = self.path / "measurement-runs" / ui.sample.run_id
        metadata = json.loads((color_run / "metadata.json").read_text(encoding="utf-8"))
        self.assertEqual((metadata["status"], metadata["saved"]), ("cancelled", 1))
        self.assertEqual(metadata["report"], "laporan.html")
        with (color_run / "results.csv").open(encoding="utf-8", newline="") as stream:
            color, = csv.DictReader(stream)
        self.assertEqual(color["status"], "COMPLETE")
        self.assertTrue(color["color_label"])
        self.assertEqual((color["sensor_at"], color["qc_decision"]), ("", ""))

    def test_missing_models_and_invalid_image_keep_capture(self):
        self.models.artifacts.clear()
        good = self.engine.capture(snapshot())
        self.assertIsNone(good.color)
        self.assertEqual(good.validity, "incomplete")
        bad_snapshot = CameraFrame(np.zeros((20, 20, 3), np.uint8), utcnow(), time.monotonic(), {})
        bad = self.engine.capture(bad_snapshot)
        self.assertEqual(bad.validity, "invalid_image")
        for sample in (good, bad):
            self.assertTrue((self.path / sample.image).is_file())

    def test_packaged_models_load_all_presets_and_reject_corruption(self):
        features = color_features(frame())
        for solver in ("adam", "lbfgs"):
            for mode in ("equal", "top_three", "fixed", "weighted"):
                with self.subTest(solver=solver, mode=mode):
                    self.config["color"].update(ensemble_solver=solver, mode=mode)
                    result = self.models.color(features)
                    self.assertEqual(len(result["members"]), 12)
                    self.assertAlmostEqual(sum(result["weights"].values()), 1)
                    self.assertAlmostEqual(sum(result["selected"]["probabilities"].values()), 1)
        (self.path / "color.json").write_bytes((BASELINE / "color.json").read_bytes())
        (self.path / "color.joblib").write_bytes(b"corrupted")
        artifact = Models(self.path, self.config["color"], include_research_fusion=False)
        self.assertNotIn("color", artifact.artifacts)

    def test_grouped_metrics_are_distinct_from_selected_ensemble(self):
        roi = frame()
        roi[:, :320] = 30
        features = color_features(roi)
        self.assertNotAlmostEqual(features["L_star"], features["L_mean_rgb"], places=1)
        baseline = self.models.color(features)
        self.assertIsNone(baseline["ensemble"])
        self.config["color"]["mode"] = "ensemble"
        ensemble = self.models.color(features)
        self.assertEqual(ensemble["ensemble"], ensemble["selected"])
        for label, score in ensemble["selected"]["probabilities"].items():
            expected = sum(w * ensemble["members"][key]["probabilities"][label]
                           for key, w in self.config["color"]["weights"].items())
            self.assertAlmostEqual(expected, score)
        self.config["color"].update(mode="weighted")
        self.models.artifacts["color"].manifest["ensemble_presets"]["lbfgs"]["weighted"]["weights"] = {
            "rgb": 0.2, "lab": 0.8,
        }
        weighted = self.models.color(features)
        for label, score in weighted["selected"]["probabilities"].items():
            expected = (0.2 * baseline["members"]["rgb"]["probabilities"][label]
                        + 0.8 * baseline["members"]["lab"]["probabilities"][label])
            self.assertAlmostEqual(expected, score)

    def test_persistent_counter_concurrent_writes_and_legacy_csv(self):
        path = self.path / "legacy"
        (path / "data").mkdir(parents=True)
        legacy = path / "data" / "hasil_warna.csv"
        legacy.write_text("ID_Sampel,Tanggal\nS042,old\n", encoding="utf-8")
        store = SampleStore(path)
        with ThreadPoolExecutor(max_workers=4) as pool:
            allocated = list(pool.map(store.start, [snapshot()] * 8))
        self.assertEqual({entry.sample_id for entry in allocated}, {f"S{n:03d}" for n in range(43, 51)})
        store = SampleStore(path)
        latest = store.start(snapshot())
        self.assertEqual(latest.sample_id, "S051")
        store.preserve_frame(latest, frame())
        store.save(latest)
        store.save(latest)
        self.assertIn("S042", legacy.read_text(encoding="utf-8"))
        self.assertEqual((path / "data" / "hasil_warna_v2.csv").read_text(encoding="utf-8").count("S051,"), 1)

    def test_camera_reconnect_releases_before_reopening_and_reports_controls(self):
        config = {**self.config["camera"], "reconnect_seconds": 0.02,
                  "acquisition_fps": 100, "exposure": -3}
        handles = []

        class FakeHandle:
            def __init__(self, n):
                self.number = n
                self.released = False

            def isOpened(self):
                return True

            def set(self, prop, value):
                return prop != cv2.CAP_PROP_EXPOSURE

            def get(self, prop):
                return 0.0

            def getBackendName(self):
                return "fixture"

            def read(self):
                return self.number > 1, frame()

            def release(self):
                self.released = True

        def fake_capture(*args):
            if handles and not handles[-1].released:
                raise AssertionError("Two live camera handles")
            handle = FakeHandle(len(handles) + 1)
            handles.append(handle)
            return handle

        camera = Camera(config, fake_capture)
        camera.start()
        try:
            camera.start()
            wait_for(lambda: camera.snapshot() is not None)
            self.assertEqual(len(handles), 2)
            self.assertFalse(camera.snapshot().settings["exposure"]["readback_matches"])
        finally:
            camera.close()
            camera.thread.join(1)
        self.assertTrue(handles[-1].released)


if __name__ == "__main__":
    unittest.main()

