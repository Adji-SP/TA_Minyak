"""OpenCV feature extraction and single-owner camera acquisition."""
import logging
import math
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone

import cv2
import numpy as np

from .color_space import RGB, research_features

LOG = logging.getLogger(__name__)
RGB_MEAN = ("R_mean", "G_mean", "B_mean")
LAB = ("L_star", "a_star", "b_star")
LAB_MEAN_RGB = ("L_mean_rgb", "a_mean_rgb", "b_mean_rgb")
FEATURE_VERSION = "aish-vision-v1"


def utcnow():
    return datetime.now(timezone.utc)


def get_center_roi(frame, roi_size=250):
    height, width = frame.shape[:2]
    size = min(width, height, roi_size)
    x, y = (width - size) // 2, (height - size) // 2
    return frame[y:y + size, x:x + size], (x, y, x + size, y + size)


def calculate_cielab(roi_bgr):
    lab = cv2.cvtColor(roi_bgr.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
    return tuple(map(float, lab.mean(axis=(0, 1), dtype=np.float64)))


def rounded_rgb_lab(rgb):
    bgr = np.asarray(rgb, dtype=np.float32).reshape(-1, 1, 3)[:, :, ::-1] / 255
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[:, 0, :]


def color_features(roi, optional=True):
    mean = np.asarray(cv2.mean(roi)[:3][::-1])
    rounded = np.rint(mean)
    features = dict(zip(RGB_MEAN + RGB + LAB + LAB_MEAN_RGB, map(float, (
        *mean, *rounded, *calculate_cielab(roi), *rounded_rgb_lab(rounded)[0],
    ))))
    features.update({name: float(values[0]) for name, values in research_features(rounded).items()})
    if optional:
        pixel = np.asarray([[mean[::-1]]], dtype=np.float32) / 255
        hsv = cv2.cvtColor(pixel, cv2.COLOR_BGR2HSV)[0, 0]
        features.update(zip(("H_mean_rgb", "S_mean_rgb", "V_mean_rgb"), map(float, hsv)))
        chroma = mean / mean.sum() if mean.sum() else np.zeros(3)
        features.update(zip(("r_chroma", "g_chroma", "b_chroma"), map(float, chroma)))
    return features


def image_quality(roi, limits):
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    metrics = {
        "mean_gray": float(gray.mean()),
        "dark_fraction": float(np.mean(gray <= 3)),
        "clipped_fraction": float(np.mean(np.any(roi >= 252, axis=2))),
        "laplacian_variance": float(cv2.Laplacian(gray, cv2.CV_32F).var()),
    }
    issues = []
    if metrics["dark_fraction"] > limits["max_dark_fraction"]:
        issues.append("ROI terlalu gelap")
    if metrics["clipped_fraction"] > limits["max_clipped_fraction"]:
        issues.append("ROI terlalu terang atau jenuh")
    minimum = limits["min_laplacian_variance"]
    if minimum is not None and metrics["laplacian_variance"] < minimum:
        issues.append("ROI kurang tajam")
    return {"valid": not issues, "issues": issues, **metrics}


@dataclass(frozen=True)
class CameraFrame:
    frame: np.ndarray
    timestamp: datetime
    monotonic: float
    settings: dict


class Camera:
    """One worker owns the handle. A single snapshot replaces the previous frame."""

    PROPERTIES = {
        "fourcc": cv2.CAP_PROP_FOURCC,
        "width": cv2.CAP_PROP_FRAME_WIDTH,
        "height": cv2.CAP_PROP_FRAME_HEIGHT,
        "auto_exposure": cv2.CAP_PROP_AUTO_EXPOSURE,
        "exposure": cv2.CAP_PROP_EXPOSURE,
        "gain": cv2.CAP_PROP_GAIN,
        "auto_white_balance": cv2.CAP_PROP_AUTO_WB,
        "white_balance": cv2.CAP_PROP_WB_TEMPERATURE,
        "auto_focus": cv2.CAP_PROP_AUTOFOCUS,
        "focus": cv2.CAP_PROP_FOCUS,
    }

    def __init__(self, config, factory=cv2.VideoCapture):
        self.config = config
        self.factory = factory
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, name="aish-camera", daemon=True)
        self.latest = None

    def start(self):
        if self.thread.ident is None:
            self.thread.start()

    def close(self):
        self.stop.set()

    def snapshot(self):
        latest = self.latest
        if latest and time.monotonic() - latest.monotonic <= self.config["frame_max_age"]:
            return latest
        return None

    def _configure(self, handle):
        requested = {name: self.config[name] for name in self.PROPERTIES
                     if self.config.get(name) is not None}
        if "fourcc" in requested:
            requested["fourcc"] = cv2.VideoWriter_fourcc(*requested["fourcc"])
        write_ok = {name: bool(handle.set(self.PROPERTIES[name], value))
                    for name, value in requested.items()}
        settings = {}
        for name, value in requested.items():
            observed = handle.get(self.PROPERTIES[name])
            settings[name] = {
                "requested": value, "readback": observed if math.isfinite(observed) else None,
                "set_returned_success": write_ok[name],
                "readback_matches": write_ok[name] and math.isclose(observed, value, abs_tol=0.01),
            }
        LOG.info("Camera backend %s and control readback %s", handle.getBackendName(), settings)
        return settings

    def _run(self):
        while not self.stop.is_set():
            handle = None
            try:
                backend = self.config["backend"]
                handle = self.factory(self.config["index"], getattr(cv2, "CAP_" + backend))
                if handle.isOpened():
                    settings = self._configure(handle)
                    interval = 1 / self.config["acquisition_fps"]
                    failed_reads = 0
                    while not self.stop.is_set():
                        started = time.monotonic()
                        ok, frame = handle.read()
                        if ok and frame is not None and frame.size:
                            failed_reads = 0
                            frame.setflags(write=False)
                            self.latest = CameraFrame(frame, utcnow(), time.monotonic(), settings)
                        else:
                            self.latest = None
                            failed_reads += 1
                            if failed_reads >= 3:
                                break
                        self.stop.wait(max(0, interval - (time.monotonic() - started)))
            except (cv2.error, OSError) as exc:
                LOG.warning("Camera reconnect: %s", exc)
            finally:
                self.latest = None
                if handle is not None:
                    handle.release()
            self.stop.wait(self.config["reconnect_seconds"])

