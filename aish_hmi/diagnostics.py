"""Inspect Linux camera controls and benchmark the local color pipeline."""
import argparse
from pathlib import Path
import subprocess
from time import perf_counter

import cv2
import numpy as np
from threadpoolctl import threadpool_limits

from .hmi import load_config
from .models import Models
from .vision import color_features, get_center_roi

BASE = Path(__file__).resolve().parent


def benchmark(models, frames, roi_size, iterations):
    artifact = models.require("color", "warna")
    domain = artifact.manifest.get("training_domain", {})
    measurements, elapsed = [], []
    cv2.setNumThreads(1)
    with threadpool_limits(limits=1):
        for i in range(iterations):
            start = perf_counter()
            roi, _ = get_center_roi(frames[i % len(frames)], roi_size)
            measured = color_features(roi)
            models.color(measured)
            elapsed.append((perf_counter() - start) * 1000)
            measurements.append(measured)
    print(f"ROI extraction and ANN inference: median {np.median(elapsed):.3f} ms, "
          f"p95 {np.percentile(elapsed, 95):.3f} ms ({iterations} runs)")
    for name, (low, high) in domain.items():
        values = [row[name] for row in measurements]
        fraction = sum(not low <= value <= high for value in values) / len(values)
        print(f"{name}: observed {min(values):.3f} to {max(values):.3f}; "
              f"training {low:.3f} to {high:.3f}; outside {fraction:.1%}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=BASE / "config.pi.json")
    parser.add_argument("--models", type=Path, default=BASE / "models")
    parser.add_argument("--controls", action="store_true")
    parser.add_argument("--images", nargs="+", type=Path, help="Full-frame saved camera images")
    parser.add_argument("--iterations", type=int, default=100)
    args = parser.parse_args()
    if not args.controls and not args.images:
        parser.error("select --controls or --images")
    if args.iterations < max(1, len(args.images or [])):
        parser.error("--iterations must cover every image at least once")
    config = load_config(args.config)
    if args.controls:
        try:
            subprocess.run(["v4l2-ctl", "--list-devices"], check=True)
            device = f"/dev/video{config['camera']['index']}"
            subprocess.run(["v4l2-ctl", "--device", device, "--list-ctrls-menus"], check=True)
        except (OSError, subprocess.CalledProcessError) as exc:
            parser.exit(1, f"Camera control check failed: {exc}\n")
    if args.images:
        frames = []
        for path in args.images:
            frame = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                parser.error(f"could not decode {path}")
            frames.append(frame)
        models = Models(args.models, config["color"], include_research_fusion=False)
        benchmark(models, frames, config["camera"]["roi_size"], args.iterations)


if __name__ == "__main__":
    main()
