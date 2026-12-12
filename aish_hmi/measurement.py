"""Measurement operations run outside the Tkinter thread."""
from dataclasses import replace

from .color_space import CLASS_NAMES, REFERENCE_LAB, RGB
from .models import MeasurementError, SampleMismatch
from .quality import AcceptanceCriteria, DECISIONS, evaluate_quality, measurement_time
from .vision import color_features, get_center_roi, image_quality, utcnow


class MeasurementEngine:
    def __init__(self, config, models, store, sensor, stop, *, citroscan=None):
        self.config = config
        self.models = models
        self.store = store
        self.sensor = sensor
        self.stop = stop
        self.citroscan = citroscan
        self.criteria = AcceptanceCriteria.parse(config["qc"])
        self.max_age = config["qc"]["max_measurement_age_seconds"]

    def update_quality(self, sample, *, mismatch=False):
        sample.qc = evaluate_quality(sample.sample_id, sample.measurement_cycle, utcnow().isoformat(),
                                     sample.color, sample.ethanol, self.criteria, max_age_seconds=self.max_age,
                                     error=sample.color_error or sample.ethanol_error or None, mismatch=mismatch)

    def capture(self, snapshot, *, run_id=None, run_sequence=None, export=True):
        sample = self.store.start(snapshot)
        sample.run_id = run_id
        sample.run_sequence = run_sequence
        self.store.preserve_frame(sample, snapshot.frame)
        roi, sample.roi = get_center_roi(snapshot.frame, self.config["camera"]["roi_size"])
        sample.image_quality = image_quality(roi, self.config["quality"])
        sample.features = color_features(roi, self.config["include_optional_features"])
        if sample.image_quality["valid"]:
            try:
                color = self.models.color(sample.features)
                selected = color["selected"]
                sample.color = {
                    **color, "sample_id": sample.sample_id,
                    "measurement_cycle": sample.measurement_cycle, "timestamp": sample.captured_at, "valid": True,
                    "rgb": [sample.features[key] for key in RGB],
                    "cielab": [sample.features[key] for key in REFERENCE_LAB],
                    "predicted_class": next(key for key, label in CLASS_NAMES.items() if label == selected["label"]),
                    "predicted_label": selected["label"],
                    "probabilities": [selected["probabilities"][label] for label in CLASS_NAMES.values()],
                }
            except MeasurementError as exc:
                sample.color_error = str(exc)
        else:
            sample.color_error = "; ".join(sample.image_quality["issues"])
        self.update_quality(sample)
        self.store.save(sample, export=export)
        return sample

    def measure_ethanol(self, sample, *, export=True):
        updated = replace(sample, reading=None, ethanol=None, fusion=None, ethanol_error="", fusion_error="")
        mismatch = False
        identity = {"sample_id": sample.sample_id, "measurement_cycle": sample.measurement_cycle}
        try:
            measurement_time(sample.captured_at, utcnow(), self.max_age)
            if self.citroscan is not None:
                updated.reading = self.citroscan.acquire_live(updated, self.stop)
                estimate = self.citroscan.estimate(updated.reading)
            else:
                artifact = self.models.require("ethanol", "etanol")
                updated.reading = self.sensor.acquire(updated, artifact.version, self.stop)
                estimate = self.models.ethanol(updated.reading)
            updated.ethanol = {
                **estimate, **{key: updated.reading.get(key) for key in identity}, "valid": True,
                "ethanol_percentage": estimate["value"], "estimated_percentage": estimate["value"],
                "measurement_timestamp": updated.reading["timestamp"],
            }
        except (OSError, ValueError) as exc:
            updated.ethanol_error = str(exc)
            mismatch = isinstance(exc, SampleMismatch)
            updated.ethanol = {**identity, "ethanol_percentage": None, "timestamp": utcnow().isoformat(),
                               "valid": False, "error": str(exc)}
        self.update_quality(updated, mismatch=mismatch)
        self.store.save(updated, multimodal=bool(updated.color and updated.ethanol["valid"]), export=export)
        return updated

    def reset_ethanol(self, sample):
        updated = replace(sample, reading=None, ethanol=None, fusion=None, ethanol_error="", fusion_error="")
        self.update_quality(updated)
        self.store.save(updated)
        return updated

    def save_multimodal(self, sample):
        if not sample.qc or sample.qc["final_result"] not in DECISIONS:
            raise MeasurementError("Lengkapi pengukuran dan kriteria QC terlebih dahulu")
        self.store.save(sample, multimodal=True)

