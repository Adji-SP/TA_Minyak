"""Capture research batches without color features, PLSR, or QC."""
import csv
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from threading import Event
from uuid import uuid4

import cv2

from .models import CHANNELS, MeasurementError
from .samples import atomic_write, json_bytes
from .vision import utcnow

GAINS = {1.0: 0, 3.7: 1, 16.0: 2, 64.0: 3}
RAW_SENSOR_VERSION = "AS7265x_intensity_acquisition_v1"


@dataclass(frozen=True)
class SensorSettings:
    gain: float = 64
    cycles: int = 49
    stabilization_seconds: float = 3

    def __post_init__(self):
        if type(self.gain) not in (int, float) or self.gain not in GAINS:
            raise ValueError("Gain sensor harus 1, 3.7, 16, atau 64×")
        if type(self.cycles) is not int or not 0 <= self.cycles <= 255:
            raise ValueError("Siklus integrasi harus 0–255")
        if (type(self.stabilization_seconds) not in (int, float)
                or not 0 <= self.stabilization_seconds <= 10):
            raise ValueError("Stabilisasi sensor harus 0–10 detik")


@dataclass(frozen=True)
class BatchSettings:
    mode: str
    sample_label: str
    count: int
    delay_seconds: float
    interval_seconds: float
    roi_width: int
    roi_height: int
    sensor: SensorSettings

    def __post_init__(self):
        if self.mode not in ("camera", "sensor", "both"):
            raise ValueError("Pilih sumber pengukuran")
        if type(self.count) is not int or not 1 <= self.count <= 1000:
            raise ValueError("Jumlah pengambilan harus 1–1000")
        for seconds in (self.delay_seconds, self.interval_seconds):
            if type(seconds) not in (int, float) or not 0 <= seconds <= 3600:
                raise ValueError("Jeda dan interval harus 0–3600 detik")
        if any(type(length) is not int or length <= 0 for length in (self.roi_width, self.roi_height)):
            raise ValueError("Lebar dan tinggi ROI harus positif")
        if len(self.sample_label) > 100:
            raise ValueError("Label sampel maksimal 100 karakter")

    @property
    def use_camera(self):
        return self.mode in ("camera", "both")

    @property
    def use_sensor(self):
        return self.mode in ("sensor", "both")


@dataclass(frozen=True)
class AcquisitionIdentity:
    sample_id: str
    measurement_cycle: str
    captured_at: str


def crop_rectangle(frame, width, height):
    frame_height, frame_width = frame.shape[:2]
    if width > frame_width or height > frame_height:
        raise MeasurementError("ROI lebih besar dari frame kamera")
    x, y = (frame_width - width) // 2, (frame_height - height) // 2
    return frame[y:y + height, x:x + width], (x, y, x + width, y + height)


def next_frame(camera, stop, *, timeout=5):
    requested = time.monotonic()
    while not stop.is_set() and time.monotonic() - requested < timeout:
        snapshot = camera.snapshot()
        if snapshot is not None and snapshot.monotonic >= requested:
            return snapshot
        stop.wait(.025)
    if stop.is_set():
        raise MeasurementError("Akuisisi dihentikan")
    raise MeasurementError("Frame baru dari kamera tidak tersedia")


def write_png(path, pixels):
    ok, encoded = cv2.imencode(".png", pixels, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not ok:
        raise MeasurementError("Gambar gagal dikodekan")
    atomic_write(path, encoded.tobytes())


class AcquisitionRunner:
    COLUMNS = ("run_id", "sample_id", "measurement_cycle", "status", "error",
               "camera_at", "sensor_at", "frame", "roi_image", "roi_bounds", "camera_settings",
               "sensor_gain", "sensor_cycles", "sensor_stabilization_seconds", "sensor_source_version",
               *CHANNELS)

    def __init__(self, destination: Path, camera, sensor, *, shutdown=None):
        self.destination = destination
        self.camera = camera
        self.sensor = sensor
        self.shutdown = shutdown if shutdown is not None else Event()

    def record(self, folder, settings, row, stop):
        cycle = row["measurement_cycle"]
        if settings.use_camera:
            snapshot = next_frame(self.camera, stop)
            roi, bounds = crop_rectangle(snapshot.frame, settings.roi_width, settings.roi_height)
            write_png(folder / "frames" / f"{cycle}.png", snapshot.frame)
            row.update(camera_at=snapshot.timestamp.isoformat(), frame=f"frames/{cycle}.png",
                       roi_bounds=json.dumps(bounds), camera_settings=json.dumps(snapshot.settings, allow_nan=False))
            write_png(folder / "roi" / f"{cycle}.png", roi)
            row["roi_image"] = f"roi/{cycle}.png"
        if settings.use_sensor:
            if stop.is_set():
                raise MeasurementError("Akuisisi dihentikan")
            if self.sensor is None:
                raise MeasurementError("Layanan sensor AS7265x tidak dikonfigurasi")
            identity = AcquisitionIdentity(row["sample_id"], cycle, row.get("camera_at") or utcnow().isoformat())
            reading = self.sensor.acquire_raw(identity, settings.sensor, self.shutdown)
            if (reading.get("sample_id"), reading.get("measurement_cycle")) != (identity.sample_id, cycle):
                raise MeasurementError("Respons sensor berasal dari pengambilan lain")
            features = reading["features"]
            if (set(features) != set(CHANNELS) or
                    not all(type(v) in (int, float) and math.isfinite(v) and v >= 0 for v in features.values())):
                raise MeasurementError("Pembacaan harus berisi 18 kanal intensitas")
            applied = reading["acquisition_settings"]
            row.update(sensor_at=reading["timestamp"], sensor_gain=applied["gain"], sensor_cycles=applied["cycles"],
                       sensor_stabilization_seconds=applied["stabilization_seconds"],
                       sensor_source_version=reading["source_version"], **features)

    def run(self, settings, stop, progress=lambda count, message: None):
        started = utcnow()
        run_id = f"{started:%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}"
        folder = self.destination / run_id
        folder.mkdir(parents=True, exist_ok=False)
        metadata = {"run_id": run_id, "mode": "raw_acquisition", "started_at": started.isoformat(),
                    "status": "running", "settings": asdict(settings)}
        atomic_write(folder / "metadata.json", json_bytes(metadata))
        completed, status, error = 0, "cancelled", ""
        try:
            with (folder / "samples.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=self.COLUMNS)
                writer.writeheader()
                stream.flush()
                progress(0, "Menunggu jeda awal…")
                if not stop.wait(settings.delay_seconds):
                    for i in range(1, settings.count + 1):
                        if stop.is_set():
                            break
                        cycle = f"{i:04d}"
                        row = {"run_id": run_id, "sample_id": f"{run_id}-{cycle}", "measurement_cycle": cycle,
                               "status": "complete"}
                        progress(completed, f"Mengambil data {i}/{settings.count}…")
                        try:
                            self.record(folder, settings, row, stop)
                        except (OSError, ValueError, cv2.error) as exc:
                            status, error = ("cancelled" if stop.is_set() else "error"), str(exc)
                            writer.writerow({**row, "status": status, "error": error})
                            stream.flush()
                            break
                        completed += 1
                        writer.writerow(row)
                        stream.flush()
                        if i < settings.count and stop.wait(settings.interval_seconds):
                            break
                    if completed == settings.count:
                        status = "complete"
        except BaseException as exc:
            status, error = "error", str(exc)
            raise
        finally:
            metadata.update(finished_at=utcnow().isoformat(), status=status, completed=completed, error=error)
            atomic_write(folder / "metadata.json", json_bytes(metadata))
        return folder, metadata
