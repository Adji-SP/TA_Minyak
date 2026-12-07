"""Measurement operations run outside the Tkinter thread."""
from dataclasses import replace

from .models import MeasurementError, SENSOR_SCHEMA
from .vision import color_features, get_center_roi, image_quality


class MeasurementEngine:
    def __init__(self, config, models, store, sensor, stop, *, citroscan=None):
        self.config = config
        self.models = models
        self.store = store
        self.sensor = sensor
        self.stop = stop
        self.citroscan = citroscan

    def capture(self, snapshot):
        sample = self.store.start(snapshot)
        self.store.preserve_frame(sample, snapshot.frame)
        roi, sample.roi = get_center_roi(snapshot.frame, self.config["camera"]["roi_size"])
        sample.image_quality = image_quality(roi, self.config["quality"])
        sample.features = color_features(roi, self.config["include_optional_features"])
        if sample.image_quality["valid"]:
            try:
                sample.color = self.models.color(sample.features)
            except MeasurementError as exc:
                sample.color_error = str(exc)
        else:
            sample.color_error = "; ".join(sample.image_quality["issues"])
        self.store.save(sample)
        return sample

    def measure_ethanol(self, sample):
        updated = replace(sample, reading=None, ethanol=None, fusion=None, ethanol_error="", fusion_error="")
        try:
            if self.citroscan is not None:
                updated.reading = self.citroscan.acquire_live(updated, self.stop)
                updated.ethanol = self.citroscan.estimate(updated.reading)
            else:
                artifact = self.models.require("ethanol", "etanol")
                updated.reading = self.sensor.acquire(updated, artifact.version, self.stop)
                updated.ethanol = self.models.ethanol(updated.reading)
        except (OSError, MeasurementError) as exc:
            updated.ethanol_error = str(exc)
        if updated.ethanol and updated.color:
            try:
                fusion = self.models.require("fusion", "multimodal")
                if updated.reading["schema"] != fusion.manifest["sensor_schema"]:
                    raise MeasurementError("Skema sensor tidak cocok dengan model multimodal")
                if updated.reading["schema"] == SENSOR_SCHEMA and fusion.manifest["blank"] != artifact.manifest["blank"]:
                    raise MeasurementError("Kalibrasi etanol dan multimodal berbeda")
                if updated.reading["schema"] != SENSOR_SCHEMA and (
                        fusion.manifest["calibration_version"] != updated.reading["calibration_version"]):
                    raise MeasurementError("Versi kalibrasi Citroscan dan multimodal berbeda")
                if updated.reading["quality"] is None:
                    raise MeasurementError("Skor kualitas sensor belum tersedia")
                calibrated_roi = fusion.manifest["roi_size"]
                x1, y1, x2, y2 = updated.roi
                if x2 - x1 != calibrated_roi or y2 - y1 != calibrated_roi:
                    raise MeasurementError("Ukuran ROI tidak cocok dengan model multimodal")
                updated.fusion = self.models.fuse(updated.features, updated.reading)
            except MeasurementError as exc:
                updated.fusion_error = str(exc)
        self.store.save(updated, multimodal=False)
        return updated

    def save_multimodal(self, sample):
        if sample.validity != "valid":
            raise MeasurementError("Lengkapi pengukuran dan prediksi multimodal terlebih dahulu")
        self.store.save(sample, multimodal=True)

