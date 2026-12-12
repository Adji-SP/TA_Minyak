"""Bridge to the existing Raspberry Pi Citroscan sensor and PLSR deployment."""
import argparse
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading

from .models import CHANNELS, CITROSCAN_SCHEMA, CITROSCAN_UNITS, MeasurementError, citroscan_features
from .samples import JsonSensorAdapter, atomic_write, json_bytes
from .vision import utcnow

LOG = logging.getLogger(__name__)


def contract(folder):
    raw = (folder / "konfigurasi_model.json").read_bytes()
    config = json.loads(raw)
    if (config["model"] != "PLSRegression" or config["input_mode"] != "intensity"
            or config["preprocessing"] != "SNV+SG" or config["n_features"] != len(CHANNELS)
            or config["wavelengths"] != [int(key[1:]) for key in CHANNELS]):
        raise ValueError("Unsupported Citroscan PLSR feature schema")
    digest = hashlib.sha256(raw + (folder / "model_plsr.joblib").read_bytes()).hexdigest()
    return config, f"citroscan-plsr-{digest[:12]}"


class CitroscanAdapter(JsonSensorAdapter):
    def __init__(self, directory, limits, settings):
        super().__init__(directory, limits, schema=CITROSCAN_SCHEMA, units=CITROSCAN_UNITS)
        self.process = None
        self.error = None
        try:
            model_dir = Path(settings["model_dir"]).expanduser().resolve()
            sensor_dir = Path(settings["sensor_module_dir"]).expanduser().resolve()
            # Preserve the virtual environment launcher instead of its base interpreter symlink.
            python = Path(settings["python"]).expanduser().absolute()
            self.config, self.version = contract(model_dir)
            self.process = subprocess.Popen([
                str(python), "-u", "-m", "aish_hmi.citroscan",
                "--mailbox", str(directory.resolve()), "--model-dir", str(model_dir),
                "--sensor-module-dir", str(sensor_dir), "--timeout-seconds", str(limits["timeout_seconds"]),
                "--started-at", utcnow().isoformat(),
            ])
        except (OSError, KeyError, ValueError, TypeError) as exc:
            LOG.error("Citroscan startup: %s", exc)
            self.error = "Model atau layanan sensor Citroscan tidak tersedia"

    def acquire_live(self, sample, stop):
        if self.error or self.process is None or self.process.poll() is not None:
            raise MeasurementError(self.error or "Layanan sensor Citroscan berhenti")
        return self.acquire(sample, self.version, stop)

    def close(self):
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()

    def estimate(self, reading):
        result = reading.get("plsr")
        if not isinstance(result, dict) or type(result.get("value")) not in (int, float):
            raise MeasurementError("Estimasi PLSR Citroscan tidak tersedia")
        value = result["value"]
        low, high = self.config["min_concentration"], self.config["max_concentration"]
        if not math.isfinite(value) or not low <= value <= high:
            raise MeasurementError(f"Estimasi di luar rentang kalibrasi {low:g}–{high:g}%")
        from .models import vector
        from .samples import parse_sensor_timestamp

        features = vector(result.get("features"), CHANNELS)
        when = parse_sensor_timestamp(result.get("timestamp"))
        acquired = parse_sensor_timestamp(reading["timestamp"])
        if not acquired <= when <= utcnow():
            raise MeasurementError("Timestamp prediksi Citroscan tidak valid")
        return {
            "value": value, "unit": "%", "timestamp": when.isoformat(),
            "model_version": self.version, "calibrated_features": features.tolist(),
            "validation_rmse_pp": self.config.get("rmsep"),
            "validation": "Citroscan model metadata (test RMSEP)",
            "preprocessing": self.config["preprocessing"],
        }


def production_pipeline(model_dir):
    import joblib
    import sklearn

    config, version = contract(model_dir)
    if sklearn.__version__ != config["versions"]["scikit-learn"]:
        raise ValueError(f"Citroscan PLSR requires scikit-learn {config['versions']['scikit-learn']}")
    model = joblib.load(model_dir / "model_plsr.joblib")

    def predict(intensity):
        features = citroscan_features(intensity, config)
        value = float(model.predict(features).ravel()[0])
        if not math.isfinite(value):
            raise MeasurementError("Keluaran PLSR Citroscan tidak valid")
        return value, dict(zip(CHANNELS, map(float, features[0])))

    return version, predict


def serve(args, stop):
    from .samples import parse_sensor_timestamp

    started = parse_sensor_timestamp(args.started_at)
    version, predict = production_pipeline(args.model_dir)
    sys.path.insert(0, str(args.sensor_module_dir))
    from sensor_etanol import NM, baca_sensor_etanol

    if tuple(f"I{int(nm)}" for nm in NM) != CHANNELS:
        raise ValueError("Citroscan driver wavelengths do not match the PLSR model")
    version_hash = hashlib.sha256((args.sensor_module_dir / "sensor_etanol.py").read_bytes()).hexdigest()[:12]
    requests, responses = args.mailbox / "requests", args.mailbox / "responses"
    archive = args.mailbox / "processed_requests"
    requests.mkdir(parents=True, exist_ok=True)
    responses.mkdir(parents=True, exist_ok=True)
    archive.mkdir(parents=True, exist_ok=True)
    LOG.info("Citroscan sensor bridge ready (%s)", version)
    while not stop.is_set():
        for path in requests.glob("*.json"):
            if stop.is_set():
                break
            try:
                archived = archive / path.name
                os.replace(path, archived)
                request = json.loads(archived.read_text(encoding="utf-8"))
                fields = ("sample_id", "measurement_cycle", "request_id", "schema", "units", "calibration_version")
                identity = {key: request[key] for key in fields}
                requested = parse_sensor_timestamp(request["requested_at"])
                now = utcnow()
                if (path.stem != request["request_id"] or requested < started
                        or not 0 <= (now - requested).total_seconds() < args.timeout_seconds
                        or (request["schema"], request["units"], request["calibration_version"])
                        != (CITROSCAN_SCHEMA, CITROSCAN_UNITS, version)):
                    continue
            except (OSError, ValueError, KeyError, TypeError):
                LOG.warning("Invalid sensor request file %s", path.name)
                continue
            try:
                intensity = list(map(float, baca_sensor_etanol()))
                acquired = utcnow()
                value, features = predict(intensity)
                measurement = {
                    "timestamp": acquired.isoformat(), "features": dict(zip(CHANNELS, intensity)),
                    "quality": sum(channel > 0 for channel in intensity) / len(CHANNELS),
                    "valid": True, "plsr": {"value": value, "features": features,
                                            "timestamp": utcnow().isoformat()},
                }
            except Exception as exc:
                LOG.warning("Citroscan acquisition failed: %s", exc)
                measurement = {"timestamp": utcnow().isoformat(), "valid": False, "error": str(exc)}
            atomic_write(responses / path.name, json_bytes({
                **identity, **measurement, "source_version": f"citroscan-as7265x-{version_hash}",
            }))
        stop.wait(.1)


def main():
    import fcntl

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mailbox", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--sensor-module-dir", type=Path, required=True)
    parser.add_argument("--timeout-seconds", type=float, required=True)
    parser.add_argument("--started-at", required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    lock_path = Path(os.environ.get("XDG_RUNTIME_DIR", "/tmp")) / f"citroscan-as7265x-{os.getuid()}.lock"
    with lock_path.open("a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        serve(args, stop)


if __name__ == "__main__":
    main()

