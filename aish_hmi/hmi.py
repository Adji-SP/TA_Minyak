"""The original AISH 800x480 Tkinter touchscreen, with live inference."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from functools import partial
import json
import logging
import math
import os
from pathlib import Path
from queue import Empty, SimpleQueue
import signal
import threading
import tkinter as tk
import webbrowser

import cv2
from PIL import Image, ImageTk
from threadpoolctl import threadpool_limits

from .acquisition import AcquisitionRunner, crop_rectangle
from .acquisition_form import AcquisitionForm
from .citroscan import CitroscanAdapter
from .color_space import REFERENCE_LAB, RGB
from .measurement import MeasurementEngine
from .measurement_run import RunSettings, run_measurements
from .models import MeasurementError, Models
from .samples import JsonSensorAdapter, SampleStore
from .vision import Camera, LAB, get_center_roi

WIDTH, HEIGHT = 800, 480
ASSETS = Path(__file__).resolve().parent / "assets" / "images"
GREEN = "#456B35"
QC_DISPLAY = {
    "WAITING": ("Menunggu pengukuran", "#626760"),
    "MEASURING": ("Pengukuran berlangsung", "#93540e"),
    "LAYAK": ("LAYAK", "#2d6a36"),
    "TIDAK LAYAK": ("TIDAK LAYAK", "#ab2424"),
    "INCOMPLETE": ("Menunggu pengukuran lengkap", "#93540e"),
    "MEASUREMENT_ERROR": ("Kesalahan pengukuran", "#93540e"),
    "CONFIGURATION_REQUIRED": ("Kriteria QC belum diatur", "#93540e"),
    "SAMPLE_MISMATCH": ("Sampel atau siklus berbeda", "#93540e"),
}
LOG = logging.getLogger(__name__)


def load_config(path):
    defaults = json.loads(Path(__file__).with_name("config.json").read_text(encoding="utf-8-sig"))
    if path:
        overrides = json.loads(path.read_text(encoding="utf-8-sig"))
        for name, value in overrides.items():
            if name not in defaults:
                raise ValueError(f"Unknown configuration entry: {name}")
            if isinstance(defaults[name], dict):
                if not isinstance(value, dict) or set(value) - set(defaults[name]):
                    raise ValueError(f"Invalid configuration entries for {name}")
                defaults[name].update(value)
            else:
                defaults[name] = value
    camera = defaults["camera"]
    for key in ("width", "height", "roi_size"):
        if type(camera[key]) is not int or camera[key] <= 0:
            raise ValueError(f"camera.{key} must be a positive integer")
    for key in ("acquisition_fps", "frame_max_age", "reconnect_seconds"):
        if not math.isfinite(camera[key]) or camera[key] <= 0:
            raise ValueError(f"camera.{key} must be positive and finite")
    if type(camera["index"]) is not int or camera["index"] < 0:
        raise ValueError("camera.index must be a non-negative camera index")
    if camera["backend"] not in ("ANY", "V4L2", "DSHOW", "MSMF"):
        raise ValueError("camera.backend must be ANY, V4L2, DSHOW or MSMF")
    fourcc = camera["fourcc"]
    if fourcc is not None and (not isinstance(fourcc, str) or len(fourcc) != 4 or not fourcc.isascii()):
        raise ValueError("camera.fourcc must be a four-character ASCII code")
    for key in ("auto_exposure", "exposure", "gain", "auto_white_balance", "white_balance", "auto_focus", "focus"):
        if camera[key] is not None and (type(camera[key]) not in (int, float) or not math.isfinite(camera[key])):
            raise ValueError(f"camera.{key} must be a finite driver value")
    if defaults["color"]["mode"] not in ("single", "ensemble", "equal", "top_three", "fixed", "weighted"):
        raise ValueError("Invalid color.mode")
    if defaults["color"]["ensemble_solver"] not in ("adam", "lbfgs"):
        raise ValueError("color.ensemble_solver must be adam or lbfgs")
    for value in defaults["sensor"].values():
        if not math.isfinite(value) or value <= 0:
            raise ValueError("Sensor timing must be positive and finite")
    age = defaults["qc"]["max_measurement_age_seconds"]
    if type(age) not in (int, float) or not math.isfinite(age) or age <= 0:
        raise ValueError("qc.max_measurement_age_seconds must be positive and finite")
    return defaults


def sample_time(sample, fmt):
    if not sample:
        return "—"
    return datetime.fromisoformat(sample.captured_at).astimezone().strftime(fmt)


def label_text(result):
    return f"{result['label']} · {result['probability']:.1%}"


class HMI:
    def __init__(self, root, config, models, camera, engine, stop):
        self.root = root
        self.config = config
        self.models = models
        self.camera = camera
        self.engine = engine
        self.stop = stop
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="aish-measurement")
        self.pending = None
        self.message = ""
        self.sample = None
        self.sample_image = None
        self.freeze_preview = False
        self.hide_fusion = False
        self.last_preview = None
        self.photo = None
        self.background = None
        self.acquisition_form = None
        self.acquisition_stop = None
        self.acquisition_progress = SimpleQueue()
        self.run_window = None
        self.run_stop = None
        self.run_progress = SimpleQueue()
        self.run_report_path = None
        root.title("HMI Minyak Atsiri")
        root.geometry(f"{WIDTH}x{HEIGHT}")
        root.resizable(False, False)
        if config["fullscreen"]:
            root.attributes("-fullscreen", True)
        root.bind("<Escape>", lambda event: self.close())
        root.bind("<F2>", lambda event: self.show_diagnostics())
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.canvas = tk.Canvas(root, width=WIDTH, height=HEIGHT, highlightthickness=0)
        self.canvas.pack()
        self.canvas.bind("<Button-1>", self.handle_click)
        self.show("cover")
        self.timer = root.after(50, self.tick)

    def close(self):
        self.root.after_cancel(self.timer)
        self.stop.set()
        if self.acquisition_stop:
            self.acquisition_stop.set()
        if self.run_stop:
            self.run_stop.set()
        self.camera.close()
        if self.engine.citroscan is not None:
            self.engine.citroscan.close()
        self.executor.shutdown(wait=False, cancel_futures=True)
        self.photo = self.background = None
        self.root.destroy()
        self.acquisition_form = None

    def text(self, x, y, value, size=11, **options):
        self.canvas.create_text(x, y, text=value, font=("Arial", size, "bold"), **options)

    def show(self, page):
        if self.acquisition_form:
            self.acquisition_form.destroy()
            self.acquisition_form = None
        self.page = page
        self.canvas.delete("all")
        self.last_preview = None
        name = "PENGEMBANG" if page == "profile" else page.upper()
        path = ASSETS / f"{name}.png"
        if page == "acquisition":
            self.show_acquisition()
        elif path.exists():
            self.show_background(path)
        else:
            self.canvas.create_rectangle(0, 0, WIDTH, HEIGHT, fill="#e3eadf", outline="")
            self.canvas.create_rectangle(16, 24, 129, 60, fill=GREEN, outline="")
            self.text(72, 42, "‹ BACK", 13, fill="white")
            self.text(400, 230, "Foto profil pengembang belum tersedia", 16, fill=GREEN)
        if page == "warna":
            self.open_camera()
        if page in ("warna", "multimodal"):
            self.canvas.create_rectangle(141, 21, 212, 63, fill=GREEN, outline="")
            self.text(176, 42, "MODE\nOTOMATIS", 8, fill="white", justify="center")
        if page == "menu":
            self.canvas.create_rectangle(674, 288, 786, 363, fill=GREEN, outline="")
            self.text(730, 326, "AKUISISI\nDATA", 11, justify="center", fill="white")
        self.render()

    def show_background(self, path):
        with Image.open(path) as image:
            self.background = ImageTk.PhotoImage(image.convert("RGB").resize((WIDTH, HEIGHT)))
        self.canvas.create_image(0, 0, image=self.background, anchor="nw")

    def open_camera(self):
        self.camera.start()

    def tick(self):
        task_ready = self.pending and self.pending[0].done()
        while True:
            try:
                self.show_run_progress(*self.run_progress.get_nowait())
            except Empty:
                break
        while True:
            try:
                completed, message = self.acquisition_progress.get_nowait()
            except Empty:
                break
            self.message = f"{message} · {completed} tersimpan"
            self.render()
        if task_ready:
            task, done, _ = self.pending
            self.pending = None
            try:
                done(task.result())
            except Exception as exc:
                LOG.exception("Measurement action failed")
                self.message = str(exc)
                if self.acquisition_stop is not None:
                    self.finish_acquisition()
                if self.run_stop is not None:
                    self.finish_measurement_run(str(exc))
            self.render()
        if self.page == "warna":
            self.update_camera()
        elif self.page == "acquisition":
            self.update_acquisition_preview()
        self.timer = self.root.after(50, self.tick)

    def submit(self, action, done, message, *, measuring=False):
        if self.pending:
            return
        self.pending = (self.executor.submit(action), done, measuring)
        self.message = message
        self.render()

    def render(self):
        if self.page == "warna":
            self.tampilkan_hasil_warna()
            self.tampilkan_performa_ann()
        elif self.page == "etanol":
            self.tampilkan_etanol()
        elif self.page == "multimodal":
            self.tampilkan_preview_multimodal()
            self.tampilkan_data_multimodal()
        self.canvas.delete("status")
        if self.message and self.page in ("warna", "etanol", "multimodal", "acquisition"):
            self.text(400, 468, self.message, 9, width=766, fill="#203617", tags="status")

    def preview(self, roi, box, caption, *, live=False):
        x, y, width, height = box
        self.canvas.delete("preview")
        if roi is None:
            self.text(x + width // 2, y + height // 2, caption, 13, fill=GREEN, tags="preview")
            return
        available_height = height - 20
        h, w = roi.shape[:2]
        scale = min(width / w, available_height / h)
        image_width, image_height = max(1, round(w * scale)), max(1, round(h * scale))
        interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
        pixels = cv2.resize(roi, (image_width, image_height), interpolation=interpolation)
        rgb = cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB)
        self.photo = ImageTk.PhotoImage(Image.fromarray(rgb))
        self.canvas.create_rectangle(x, y, x + width, y + available_height, fill="#252a24",
                                     outline="", tags="preview")
        ix, iy = x + (width - image_width) // 2, y + (available_height - image_height) // 2
        self.canvas.create_image(ix, iy,
                                 anchor="nw", image=self.photo, tags="preview")
        if live:
            self.canvas.create_rectangle(ix + 1, iy + 1, ix + image_width - 1, iy + image_height - 1,
                                         outline="#dd4439", width=2, tags="preview")
        self.canvas.create_rectangle(x, y + height - 20, x + width, y + height, fill=GREEN, tags="preview")
        self.text(x + width // 2, y + height - 10, caption, 9, fill="white", tags="preview")

    def update_camera(self):
        if self.freeze_preview and self.sample_image is not None:
            roi = self.captured_roi()
            rgb = ", ".join(f"{self.sample.features[key]:g}" for key in RGB)
            caption = f"{self.sample.sample_id} · RGB {rgb}"
            key = ("capture", self.sample.sample_id)
        else:
            snapshot = self.camera.snapshot()
            if snapshot:
                roi, _ = get_center_roi(snapshot.frame, self.config["camera"]["roi_size"])
                caption = "ROI kamera langsung"
                key = ("live", snapshot.monotonic)
            else:
                roi, caption, key = None, "Mencari kamera…", ("waiting",)
        if key != self.last_preview:
            self.preview(roi, (33, 147, 331, 242), caption, live=key[0] == "live")
            self.last_preview = key

    def captured_roi(self):
        if self.sample_image is None:
            return None
        x1, y1, x2, y2 = self.sample.roi
        return self.sample_image[y1:y2, x1:x2]

    def show_acquisition(self):
        self.show_background(ASSETS / "WARNA.png")
        self.canvas.create_rectangle(183, 6, 617, 77, fill="#e5ece1", outline="")
        self.text(400, 42, "AKUISISI DATA", 20, fill=GREEN)
        self.canvas.create_rectangle(32, 114, 365, 146, fill="#496a36", outline="")
        self.text(198, 130, "Preview ROI", 14, fill="white")
        self.canvas.create_rectangle(42, 401, 357, 446, fill="#496a36", outline="")
        self.acquisition_form = AcquisitionForm(
            self.canvas, self.config["camera"]["roi_size"], self.engine.citroscan is not None,
            self.start_acquisition, self.stop_acquisition,
        )
        self.canvas.create_window(372, 114, window=self.acquisition_form, anchor="nw")
        self.message = ""
        self.open_camera()

    def update_acquisition_preview(self):
        snapshot = self.camera.snapshot()
        dimensions = self.acquisition_form.preview_size(self.config["camera"]["roi_size"])
        key = (snapshot.monotonic if snapshot else None, dimensions)
        if key == self.last_preview:
            return
        roi, caption = None, "Mencari kamera…"
        if snapshot:
            try:
                roi, _ = crop_rectangle(snapshot.frame, *dimensions)
                caption = f"ROI {dimensions[0]} × {dimensions[1]}"
            except MeasurementError as exc:
                caption = str(exc)
        self.preview(roi, (33, 147, 331, 243), caption, live=roi is not None)
        self.last_preview = key

    def start_acquisition(self):
        if self.pending:
            return
        try:
            settings = self.acquisition_form.settings()
            sensor = self.engine.citroscan
            if settings.use_sensor:
                if sensor is None:
                    raise MeasurementError("Layanan sensor AS7265x tidak dikonfigurasi")
                sensor.check_service()
        except ValueError as exc:
            self.message = str(exc)
            self.render()
            return
        self.acquisition_stop = threading.Event()
        stop = self.acquisition_stop
        runner = AcquisitionRunner(self.engine.store.root / "acquisition", self.camera, sensor, shutdown=self.stop)
        self.acquisition_form.busy(True)

        def completed(result):
            folder, summary = result
            self.message = f"{summary['completed']}/{settings.count} tersimpan · {folder.name}"
            if summary["error"]:
                self.message = f"{summary['completed']} tersimpan · {summary['error']}"
            self.finish_acquisition()

        self.submit(lambda: runner.run(settings, stop, lambda count, message: self.acquisition_progress.put(
            (count, message))), completed, "Menyiapkan batch…")

    def stop_acquisition(self):
        if self.acquisition_stop:
            self.acquisition_stop.set()
            self.message = "Menghentikan akuisisi…"
            self.render()

    def finish_acquisition(self):
        self.acquisition_stop = None
        if self.acquisition_form:
            self.acquisition_form.busy(False)

    def show_run_controls(self):
        if self.pending:
            return
        multimodal = self.page == "multimodal"
        window = self.run_window = tk.Toplevel(self.root)
        window.title("Pengukuran Otomatis")
        window.transient(self.root)
        window.configure(background="#e5ece1", padx=18, pady=15)
        window.resizable(False, False)
        window.columnconfigure((0, 1), weight=1)
        window.protocol("WM_DELETE_WINDOW", self.close_run_controls)
        window.bind("<Escape>", lambda event: self.close_run_controls())
        mode = "Multimodal" if multimodal else "Warna"
        tk.Label(window, text=f"Pengukuran Otomatis · {mode}", bg=GREEN, fg="white",
                 font=("Arial", 14, "bold"), pady=8).grid(row=0, columnspan=2, sticky="ew", pady=(0, 8))
        entries = []
        for row, (label, default) in enumerate((("Jumlah siklus (0 = terus-menerus)", "25"),
                                                 ("Jeda awal (detik)", "0"),
                                                 ("Interval antar siklus (detik)", "30")), 1):
            tk.Label(window, text=label, bg="#e5ece1", fg=GREEN).grid(row=row, column=0, sticky="w", pady=4)
            entry = tk.Entry(window, width=10, justify="center")
            entry.insert(0, default)
            entry.grid(row=row, column=1, sticky="ew", padx=(12, 0), ipady=3)
            entries.append(entry)
        self.run_entries = entries
        self.run_status = tk.Label(window, bg="#e5ece1", fg=GREEN, width=50, wraplength=360)
        self.run_status.grid(row=4, columnspan=2, pady=(5, 0))
        self.run_result = tk.Label(window, bg="#e5ece1", fg=GREEN, width=50, wraplength=360)
        self.run_result.grid(row=5, columnspan=2, pady=(5, 0))
        self.run_start_button = tk.Button(window, text="Mulai", bg=GREEN, fg="white", pady=5,
                                          command=lambda: self.start_measurement_run(multimodal))
        self.run_start_button.grid(row=6, column=0, sticky="ew", padx=(0, 4), pady=(8, 0))
        self.run_stop_button = tk.Button(window, text="Hentikan", state="disabled", pady=5,
                                         command=self.stop_measurement_run)
        self.run_stop_button.grid(row=6, column=1, sticky="ew", padx=(4, 0), pady=(8, 0))
        self.run_report_button = tk.Button(window, text="Buka laporan", state="disabled", pady=5,
                                           command=self.open_run_report)
        self.run_report_button.grid(row=7, columnspan=2, sticky="ew", pady=(5, 0))
        self.run_report_path = None
        window.update_idletasks()
        window.geometry(f"+{self.root.winfo_rootx() + (WIDTH - window.winfo_reqwidth()) // 2}"
                        f"+{self.root.winfo_rooty() + (HEIGHT - window.winfo_reqheight()) // 2}")
        window.grab_set()
        entries[0].focus_set()

    def start_measurement_run(self, multimodal):
        if self.pending:
            return
        try:
            count, delay, interval = (entry.get() for entry in self.run_entries)
            count, delay, interval = int(count), float(delay), float(interval)
        except ValueError:
            self.run_status.configure(text="Masukkan jumlah, jeda, dan interval yang valid")
            return
        try:
            settings = RunSettings(multimodal, count, delay, interval)
        except ValueError as exc:
            self.run_status.configure(text=str(exc))
            return
        self.open_camera()
        self.run_stop = stop = threading.Event()
        self.run_report_path = None
        self.run_report_button.configure(state="disabled")
        self.run_status.configure(text="Menunggu pengukuran pertama…")
        self.run_result.configure(text="")
        for control in (*self.run_entries, self.run_start_button):
            control.configure(state="disabled")
        self.run_stop_button.configure(state="normal")

        def completed(result):
            folder, summary = result
            label = {"complete": "Selesai", "cancelled": "Dihentikan", "error": "Run gagal"}[summary["status"]]
            if summary.get("report"):
                self.run_report_path = folder / summary["report"]
                self.run_report_button.configure(state="normal")
            issue = summary.get("error") or summary.get("report_error")
            if issue:
                self.run_result.configure(text=issue)
            self.finish_measurement_run(f"{label} · {summary['saved']}/{summary['attempted']} tersimpan · {folder.name}")

        action = partial(run_measurements, self.engine, self.camera, settings, stop, self.run_progress.put)
        self.submit(action, completed, "Pengukuran otomatis…")

    def show_run_progress(self, attempted, saved, sample, snapshot, result):
        if sample:
            self.sample, self.sample_image = sample, snapshot.frame
            self.freeze_preview, self.hide_fusion = True, False
            self.last_preview = None
        details = [result.get("sample_id"), result.get("color_label")]
        if result.get("ethanol_percent") is not None:
            details.append(f"Etanol {result['ethanol_percent']:.2f}%")
        qc = result.get("qc_decision") or result.get("qc_status")
        if qc:
            details.append(QC_DISPLAY[qc][0])
        details.append(result.get("error"))
        self.run_result.configure(text=" · ".join(part for part in details if part))
        if not self.run_stop.is_set():
            self.run_status.configure(text=f"{saved}/{attempted} siklus tersimpan")
        self.render()

    def stop_measurement_run(self):
        self.run_stop.set()
        self.run_stop_button.configure(state="disabled")
        self.run_status.configure(text="Menghentikan setelah pengukuran berjalan…")

    def finish_measurement_run(self, message):
        self.run_stop = None
        self.message = message
        self.run_status.configure(text=message)
        for control in (*self.run_entries, self.run_start_button):
            control.configure(state="normal")
        self.run_stop_button.configure(state="disabled")

    def close_run_controls(self):
        if self.run_stop is not None:
            self.stop_measurement_run()
        else:
            self.run_window.destroy()
            self.run_window = None

    def open_run_report(self):
        path = self.run_report_path.resolve()
        try:
            if path.is_file() and webbrowser.open_new_tab(path.as_uri()):
                return
        except (OSError, webbrowser.Error):
            LOG.exception("Could not open run report")
        self.run_result.configure(text=f"Buka di browser · {path}")

    def capture_warna(self):
        if self.pending:
            return
        snapshot = self.camera.snapshot()
        if snapshot is None:
            self.message = "Frame kamera belum tersedia"
            self.render()
            return
        self.sample = self.sample_image = None
        self.freeze_preview = self.hide_fusion = False

        def captured(sample):
            self.sample = sample
            self.sample_image = snapshot.frame
            self.freeze_preview = True
            self.hide_fusion = False
            self.message = sample.color_error or f"{sample.sample_id} tersimpan"
            if sample.color:
                self.mulai_prediksi_etanol()

        self.submit(lambda: self.engine.capture(snapshot), captured, "Mengukur warna…", measuring=True)

    def refresh_warna(self):
        self.freeze_preview = False
        self.message = ""
        self.render()

    def delete_warna(self):
        if not self.pending:
            self.sample = self.sample_image = None
            self.refresh_warna()

    def save_warna(self):
        sample = self.sample
        if sample:
            self.submit(lambda: self.engine.store.save(sample), lambda _: self.saved(), "Menyimpan sampel…")

    def saved(self):
        self.message = f"{self.sample.sample_id} tersimpan"

    def draw_lab(self, y, tag):
        features = self.sample.features if self.sample else None
        for x, reference, legacy in zip((430, 570, 711), REFERENCE_LAB, LAB):
            self.text(x, y, f"{features.get(reference, features.get(legacy)):.2f}" if features else "—", 12, tags=tag)

    def tampilkan_hasil_warna(self):
        tag = "hasil_warna"
        self.canvas.delete(tag)
        self.draw_lab(207, tag)
        if not self.sample:
            result = "—"
        elif self.sample.color:
            result = label_text(self.sample.color["selected"])
        else:
            result = "Pengukuran belum valid"
        self.text(581, 424, result, 10, width=244, fill=GREEN, tags=tag)
        if self.sample and self.sample.color and self.sample.color["outside_training_range"]:
            self.text(579, 443, "Di luar rentang data latih", 7, fill="#93540e", tags=tag)

    def tampilkan_performa_ann(self):
        tag = "hasil_ann"
        self.canvas.delete(tag)
        artifact = self.models.artifacts.get("color")
        key = self.models.color_selection(artifact)[0] if artifact else None
        metrics = artifact.metrics.get(key, {}) if artifact else {}
        for x, y, metric in ((474, 313, "accuracy"), (667, 313, "precision"),
                             (474, 370, "recall"), (667, 370, "f1")):
            self.text(x, y, f"{metrics[metric]:.2%}" if metric in metrics else "—", tags=tag)
        if not artifact:
            note = "Model warna tidak tersedia"
        elif not metrics:
            note = "Bobot ini belum divalidasi"
        else:
            note = "Validasi per kelompok konsentrasi"
        self.text(570, 269, note, 7, fill="white", tags=tag)
        self.text(743, 269, "Detail · F2", 7, fill="white", tags=tag)

    def show_diagnostics(self):
        if getattr(self, "diagnostics", None) and self.diagnostics.winfo_exists():
            self.diagnostics.lift()
            return
        self.diagnostics = tk.Toplevel(self.root)
        self.diagnostics.title("Diagnostik AISH")
        self.diagnostics.geometry("580x400")
        content = tk.Text(self.diagnostics, wrap="word", padx=12, pady=10)
        content.pack(expand=True, fill="both")
        tk.Button(self.diagnostics, text="Tutup", command=self.diagnostics.destroy).pack(pady=5)
        sample = self.sample
        lines = ["Kamera: " + ("frame tersedia" if self.camera.snapshot() else "menunggu frame")]
        sensor = self.engine.citroscan
        if sensor:
            bridge = sensor.process is not None and sensor.process.poll() is None
            lines.append("Layanan AS7265x: " + ("aktif" if bridge else "tidak tersedia"))
        else:
            lines.append("Sensor: adaptor berkas JSON")
        if sample:
            lines.extend([f"Sampel {sample.sample_id} · siklus {sample.measurement_cycle}", ""])
            if sample.color:
                color = sample.color
                lines.append(f"Model {color['model_version']} · {color.get('member') or color['mode']}")
                for member, prediction in color["members"].items():
                    weight = color.get("weights", {}).get(member)
                    details = ", ".join(f"{label} {p:.1%}" for label, p in prediction["probabilities"].items())
                    lines.append(f"{member}: {details}" + (f" · bobot {weight:.1%}" if weight is not None else ""))
                if color["outside_training_range"]:
                    lines.append("Di luar rentang data latih: " + ", ".join(color["outside_training_range"]))
            if sample.ethanol_error:
                lines.append(f"Etanol: {sample.ethanol_error}")
            elif sample.ethanol:
                lines.append(f"Etanol: {sample.ethanol['value']:.2f}% · {sample.ethanol['model_version']}")
        content.insert("1.0", "\n".join(lines))
        content.configure(state="disabled")

    def tampilkan_etanol(self):
        tag = "hasil_etanol"
        self.canvas.delete(tag)
        sample = self.sample
        self.text(270, 223, sample.sample_id if sample else "—", 13, tags=tag)
        self.text(590, 223, sample_time(sample, "%d/%m/%Y"), 13, tags=tag)
        if sample and sample.ethanol and sample.ethanol["valid"]:
            result = f"{sample.ethanol['value']:.2f} %"
        elif sample and sample.ethanol_error:
            result = "Estimasi tidak tersedia"
        else:
            result = "—" if sample else "Ambil sampel di Pengukuran Warna"
        self.text(400, 335, result, 17, width=435, fill=GREEN, tags=tag)

    def mulai_prediksi_etanol(self):
        sample = self.sample
        if not sample:
            self.message = "Ambil foto sampel terlebih dahulu"
            self.render()
            return
        if sample.ethanol and sample.ethanol["valid"]:
            self.message = f"{sample.sample_id} · estimasi tersimpan"
            self.render()
            return

        def measured(updated):
            if self.sample and updated.sample_id == self.sample.sample_id:
                self.sample = updated
                self.hide_fusion = False
                self.message = updated.ethanol_error or f"{updated.sample_id} · estimasi tersimpan"

        self.submit(lambda: self.engine.measure_ethanol(sample), measured, "Menunggu respons sensor…", measuring=True)

    def reset_etanol(self):
        if self.sample and not self.pending:
            sample = self.sample
            def reset(updated):
                self.sample = updated
                self.message = ""

            self.submit(lambda: self.engine.reset_ethanol(sample), reset, "Mereset pengukuran…")

    def update_hasil_multimodal(self):
        sample = self.sample
        if self.pending and self.pending[2]:
            return QC_DISPLAY["MEASURING"]
        if not sample or self.hide_fusion or not sample.qc:
            return QC_DISPLAY["WAITING"]
        return QC_DISPLAY[sample.qc["final_result"] or sample.qc["measurement_status"]]

    def tampilkan_preview_multimodal(self):
        caption = f"ROI pengukuran · {self.sample.sample_id}" if self.sample else "Belum ada sampel"
        self.preview(self.captured_roi(), (33, 150, 331, 243), caption)

    def tampilkan_data_multimodal(self):
        tag = "multimodal_data"
        self.canvas.delete(tag)
        sample = self.sample
        self.text(471, 170, sample.sample_id if sample else "—", anchor="w", fill="white", tags=tag)
        self.text(471, 190, sample_time(sample, "%d/%m/%Y %H:%M:%S"),
                  10, anchor="w", fill="white", tags=tag)
        if sample and sample.color:
            self.text(760, 172, label_text(sample.color["selected"]), 8, anchor="e",
                      fill="white", tags=tag)
        qc = sample.qc if sample else None
        if qc:
            status = f"Warna {qc['color_status'] or '—'} · Etanol {qc['ethanol_status'] or '—'}"
            self.text(760, 190, status, 8, anchor="e", fill="white", tags=tag)
        self.draw_lab(309, tag)
        ethanol = sample.ethanol if sample and sample.ethanol and sample.ethanol["valid"] else None
        self.text(570, 373, f"{ethanol['value']:.2f} %" if ethanol else "—", 12, tags=tag)
        label, color = self.update_hasil_multimodal()
        self.text(659, 426, label, 9, width=198, justify="center", fill=color, tags=tag)

    def refresh_multimodal(self):
        self.hide_fusion = False
        self.message = ""
        self.render()

    def delete_multimodal(self):
        if not self.pending:
            self.hide_fusion = True
            self.message = "Tampilan direset"
            self.render()

    def save_multimodal(self):
        sample = self.sample
        if sample and not self.hide_fusion:
            self.submit(lambda: self.engine.save_multimodal(sample), lambda _: self.saved(),
                        "Menyimpan hasil multimodal…")

    def handle_click(self, event):
        x, y = event.x, event.y
        if self.page == "cover":
            if 300 <= x <= 500 and 265 <= y <= 325:
                self.show("menu")
            return
        if 10 <= x <= 140 and 15 <= y <= 70:
            if self.page == "acquisition" and self.acquisition_stop is not None:
                self.stop_acquisition()
                return
            self.show("cover" if self.page == "menu" else "menu")
            return
        if self.page == "menu" and 674 <= x <= 786 and 288 <= y <= 363:
            self.show("acquisition")
            return
        if self.page in ("warna", "multimodal") and 141 <= x <= 212 and 21 <= y <= 63:
            self.show_run_controls()
            return
        if self.page == "warna" and 390 <= x <= 768 and 235 <= y <= 275:
            self.show_diagnostics()
            return
        if self.page == "menu" and 160 <= x <= 660:
            for top, bottom, screen in ((110, 190, "warna"), (195, 280, "etanol"),
                                        (285, 370, "multimodal"), (375, 455, "profile")):
                if top <= y <= bottom:
                    self.show(screen)
                    return
        buttons = {
            "warna": [(39, 150, self.capture_warna), (151, 257, self.refresh_warna),
                      (258, 363, self.delete_warna), (710, 775, self.save_warna)],
            "etanol": [(125, 390, self.mulai_prediksi_etanol), (410, 675, self.reset_etanol)],
            "multimodal": [(32, 131, self.save_multimodal), (150, 245, self.delete_multimodal),
                           (260, 363, self.refresh_multimodal)],
        }
        if 393 <= y <= 455:
            for left, right, callback in buttons.get(self.page, ()):
                if left <= x <= right:
                    callback()
                    break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    base = Path(__file__).resolve().parent
    parser.add_argument("--config", type=Path)
    parser.add_argument("--state", type=Path, default=Path(os.environ.get("AISH_STATE_DIR", base / "state")))
    parser.add_argument("--models", type=Path, default=base / "models")
    parser.add_argument("--sensor-dir", type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    config = load_config(args.config)
    cv2.setNumThreads(1)
    with threadpool_limits(limits=1):
        models = Models(args.models, config["color"], include_research_fusion=False)
        store = SampleStore(args.state)
        adapter = JsonSensorAdapter(args.sensor_dir or args.state / "sensor", config["sensor"])
        stop = threading.Event()
        root = tk.Tk()
        citroscan = None
        if config["citroscan"]["python"]:
            mailbox = (args.sensor_dir or args.state / "sensor") / "citroscan"
            citroscan = CitroscanAdapter(mailbox, config["sensor"], config["citroscan"])
        engine = MeasurementEngine(config, models, store, adapter, stop, citroscan=citroscan)
        interface = HMI(root, config, models, Camera(config["camera"]), engine, stop)
        signal.signal(signal.SIGTERM, lambda *_: root.after(0, interface.close))
        root.mainloop()

