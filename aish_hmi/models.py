"""Load deployed scikit-learn artifacts and make measurements."""
import hashlib
import json
import logging
from dataclasses import dataclass

import joblib
import numpy as np
import scipy
import sklearn
from scipy.signal import savgol_filter

from .vision import FEATURE_VERSION, utcnow

LOG = logging.getLogger(__name__)
CHANNELS = tuple(f"I{w}" for w in (
    410, 435, 460, 485, 510, 535, 560, 585, 610, 645, 680, 705, 730, 760, 810, 860, 900, 940
))
SENSOR_SCHEMA = "AS7265x_workbook_intensity_v1"
SENSOR_UNITS = "AS7265x_workbook_intensity"
CITROSCAN_SCHEMA = "citroscan_as7265x_calibrated_v1"
CITROSCAN_UNITS = "AS7265x_calibrated_intensity"
ETHANOL_UNIT = "%"
LIBRARIES = {"scikit-learn": sklearn.__version__, "numpy": np.__version__, "scipy": scipy.__version__}


class MeasurementError(ValueError):
    """Measurement could not be accepted."""


def vector(data, fields):
    try:
        vals = [data[field] for field in fields]
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in vals):
            raise ValueError
        values = np.asarray(vals, dtype=float)
    except (KeyError, TypeError, ValueError) as exc:
        raise MeasurementError("Fitur tidak lengkap atau salah format") from exc
    if not np.isfinite(values).all():
        raise MeasurementError("Fitur harus berisi angka hingga")
    return values


@dataclass(frozen=True)
class Artifact:
    manifest: dict
    payload: dict

    @property
    def version(self):
        return self.manifest["version"]

    @property
    def metrics(self):
        return self.manifest.get("metrics", {})


def load_artifact(folder, name):
    manifest = json.loads((folder / f"{name}.json").read_text(encoding="utf-8"))
    if manifest["kind"] != name or manifest["format"] != 1:
        raise ValueError("artifact kind or format mismatch")
    if manifest["libraries"] != LIBRARIES:
        raise ValueError(f"expected libraries {manifest['libraries']}; found {LIBRARIES}")
    if manifest.get("vision_schema", FEATURE_VERSION) != FEATURE_VERSION:
        raise ValueError("vision feature schema mismatch")
    if name == "ethanol" and manifest["sensor_schema"] != SENSOR_SCHEMA:
        raise ValueError("sensor feature schema mismatch")
    if name == "fusion" and manifest["sensor_schema"] not in (SENSOR_SCHEMA, CITROSCAN_SCHEMA):
        raise ValueError("sensor feature schema mismatch")
    model_path = folder / f"{name}.joblib"
    if hashlib.sha256(model_path.read_bytes()).hexdigest() != manifest["sha256"]:
        raise ValueError("artifact checksum mismatch")
    return Artifact(manifest, joblib.load(model_path))


def probabilities(estimator, x):
    values = estimator.predict_proba(np.atleast_2d(x))[0]
    if not np.isfinite(values).all() or np.any(values < 0) or not np.isclose(values.sum(), 1):
        raise MeasurementError("Probabilitas model tidak valid")
    return dict(zip(map(str, estimator.classes_), map(float, values)))


def prediction(probs):
    label = max(probs, key=probs.get)
    return {"label": label, "probability": probs[label], "probabilities": probs}


def absorbance(intensity, blank):
    intensity, blank = np.asarray(intensity, dtype=float), np.asarray(blank, dtype=float)
    if (not np.isfinite(intensity).all() or (intensity <= 0).any()
            or not np.isfinite(blank).all() or (blank <= 0).any()):
        raise MeasurementError("Intensitas atau blanko tidak valid")
    result = np.log10(blank) - np.log10(intensity)
    return result


def citroscan_features(intensity, config):
    spectrum = np.atleast_2d(np.asarray(intensity, dtype=float))
    if (spectrum.shape[1] != len(CHANNELS) or not np.isfinite(spectrum).all()
            or (spectrum < 0).any()):
        raise MeasurementError("Spektrum Citroscan tidak valid")
    deviation = spectrum.std(axis=1, keepdims=True, ddof=config["snv_ddof"])
    if not np.isfinite(deviation).all() or (deviation <= 0).any():
        raise MeasurementError("Spektrum Citroscan konstan")
    normalized = (spectrum - spectrum.mean(axis=1, keepdims=True)) / deviation
    return savgol_filter(
        normalized, window_length=config["sg_window"], polyorder=config["sg_polyorder"],
        deriv=config["sg_derivative"], axis=1, mode="interp",
    )


def estimated_ethanol(artifact, reading):
    calibration = artifact.manifest
    intensity = vector(reading["features"], CHANNELS)
    signal = absorbance(intensity, calibration["blank"])
    output = float(np.asarray(artifact.payload["regressor"].predict(signal[None])).ravel()[0])
    low, high = calibration["valid_range"]
    if not np.isfinite(output) or not low <= output <= high:
        raise MeasurementError(f"Estimasi di luar rentang kalibrasi {low:g}–{high:g}%")
    return {
        "value": output, "unit": ETHANOL_UNIT, "timestamp": utcnow().isoformat(),
        "model_version": artifact.version, "calibrated_features": signal.tolist(),
        "validation_rmse_pp": artifact.metrics.get("rmse_pp"),
    }


def stage_outputs(color_estimator, ethanol_estimator, camera, spectral):
    probs = color_estimator.predict_proba(camera)
    safe = np.clip(probs, np.finfo(float).tiny, 1)
    entropy = -(probs * np.log(safe)).sum(axis=1)
    concentrations = np.asarray(ethanol_estimator.predict(spectral)).ravel()
    return np.column_stack((probs, concentrations, entropy))


class GroupedStack:
    """Fitted classifiers and the logistic model trained on their held-out predictions."""

    def __init__(self, bases, meta):
        self.bases = bases
        self.meta = meta
        self.classes_ = meta.classes_

    def predict_proba(self, x):
        return self.meta.predict_proba(self.inputs(x))

    def predict(self, x):
        return self.meta.predict(self.inputs(x))

    def inputs(self, x):
        return np.column_stack([model.predict_proba(x) for model in self.bases])


def fusion_matrix(approach, camera, spectral, quality, stage=None):
    raw = np.column_stack((camera, spectral, quality))
    if approach == "early":
        return raw
    late = np.column_stack((stage, quality))
    if approach == "late":
        return late
    if approach == "hybrid":
        return np.column_stack((raw, stage))
    raise ValueError(f"unknown fusion approach {approach}")


class Models:
    def __init__(self, folder, color_config):
        self.artifacts = {}
        for name in ("color", "ethanol", "fusion"):
            try:
                self.artifacts[name] = load_artifact(folder, name)
                LOG.info("Loaded %s model %s", name, self.artifacts[name].version)
            except Exception as exc:
                LOG.warning("%s model unavailable: %s", name, exc)
        self.color_config = color_config

    def require(self, name, description):
        if name not in self.artifacts:
            raise MeasurementError(f"Model {description} tidak tersedia")
        return self.artifacts[name]

    def color(self, features):
        artifact = self.require("color", "warna")
        members = {
            name: prediction(probabilities(estimator, vector(features, artifact.manifest["features"][name])))
            for name, estimator in artifact.payload.items()
        }
        result = {"model_version": artifact.version, "members": members, "ensemble": None}
        mode = self.color_config["mode"]
        if mode == "single":
            member = self.color_config.get("member", "rgb")
            if member not in members:
                raise MeasurementError(f"Model warna tidak tersedia: {member}")
            return {**result, "selected": members[member], "mode": mode, "member": member}
        weights = artifact.manifest.get("ensemble_weights") if mode == "weighted" else self.color_config["weights"]
        if not weights or set(weights) - set(members):
            raise MeasurementError("Bobot ensemble tidak cocok dengan model warna")
        weight_values = vector(weights, tuple(weights))
        if (weight_values < 0).any() or not np.isfinite(weight_values.sum()) or weight_values.sum() <= 0:
            raise MeasurementError("Bobot ensemble tidak valid")
        classes = set(members["rgb"]["probabilities"])
        if any(set(member["probabilities"]) != classes for member in members.values()):
            raise MeasurementError("Kelas model warna berbeda")
        ensemble = prediction({
            label: float(sum((w / weight_values.sum()) * members[name]["probabilities"][label]
                             for name, w in weights.items()))
            for label in sorted(classes)
        })
        return {**result, "selected": ensemble, "ensemble": ensemble, "mode": mode, "weights": weights}

    def ethanol(self, reading):
        return estimated_ethanol(self.require("ethanol", "etanol"), reading)

    def fuse(self, features, reading):
        artifact = self.require("fusion", "multimodal")
        manifest, payload = artifact.manifest, artifact.payload
        camera = vector(features, manifest["camera_features"])[None]
        intensity = vector(reading["features"], CHANNELS)
        if manifest["sensor_schema"] == CITROSCAN_SCHEMA:
            spectral = citroscan_features(intensity, manifest["sensor_preprocessing"])
        else:
            spectral = absorbance(intensity, manifest["blank"])[None]
        quality = np.asarray([[reading["quality"]]])
        approach = manifest["approach"]
        stage = None if approach == "early" else stage_outputs(
            payload["color_stage"], payload["ethanol_stage"], camera, spectral,
        )
        x = fusion_matrix(approach, camera, spectral, quality, stage)
        result = prediction(probabilities(payload["classifier"], x))
        return {**result, "model_version": artifact.version, "approach": approach,
                "target": manifest["target"], "timestamp": utcnow().isoformat()}

