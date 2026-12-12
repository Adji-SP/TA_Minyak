"""Run timed production measurements with one fresh frame per cycle."""
import csv
from dataclasses import asdict, dataclass
import itertools
import json
import logging
import math
from threading import TIMEOUT_MAX
from uuid import uuid4

from .acquisition import next_frame
from .models import MeasurementError
from .run_report import build_report
from .samples import atomic_write, json_bytes
from .vision import utcnow

LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class RunSettings:
    multimodal: bool
    count: int
    initial_delay: float
    interval: float

    def __post_init__(self):
        if self.count < 0:
            raise ValueError("Jumlah siklus harus 0 atau lebih")
        if any(not math.isfinite(seconds) or not 0 <= seconds < TIMEOUT_MAX
               for seconds in (self.initial_delay, self.interval)):
            raise ValueError("Jeda dan interval harus berupa angka positif atau nol")


COLUMNS = ("sequence", "attempted_at", "sample_id", "measurement_cycle", "image", "camera_at", "sensor_at",
           "color_label", "color_score", "color_model", "ethanol_percent", "ethanol_model", "criteria_version",
           "qc_status", "qc_decision", "status", "error")


def sample_result(sample, multimodal):
    color = sample.color or {}
    score = color.get("selected", {})
    ethanol = sample.ethanol or {}
    qc = sample.qc or {}
    qc_status = qc.get("measurement_status") if multimodal else None
    return {
        "sample_id": sample.sample_id, "measurement_cycle": sample.measurement_cycle, "image": sample.image,
        "camera_at": sample.captured_at, "sensor_at": (sample.reading or {}).get("timestamp"),
        "color_label": score.get("label"), "color_score": score.get("probability"),
        "color_model": color.get("model_version"), "ethanol_percent": ethanol.get("value"),
        "ethanol_model": ethanol.get("model_version"),
        "criteria_version": qc.get("criteria_version") if multimodal else None,
        "qc_status": qc_status, "qc_decision": qc.get("final_result") if multimodal else None,
        "status": qc_status if multimodal else ("COMPLETE" if color else "MEASUREMENT_ERROR"),
        "error": sample.color_error or sample.ethanol_error or (qc.get("error") if multimodal else None),
    }


def run_measurements(engine, camera, settings, stop, progress):
    engine.models.require("color", "warna")
    started = utcnow()
    run_id = f"{started:%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}"
    folder = engine.store.root / "measurement-runs" / run_id
    folder.mkdir(parents=True, exist_ok=False)
    metadata = {
        "run_id": run_id, "started_at": started.isoformat(), "settings": asdict(settings), "status": "running",
        "roi_size": engine.config["camera"]["roi_size"], "max_measurement_age_seconds": engine.max_age,
        "criteria": asdict(engine.criteria) if settings.multimodal and engine.criteria else None,
    }
    metadata_path = folder / "metadata.json"
    atomic_write(metadata_path, json_bytes(metadata))
    attempted = saved = 0
    status, error = "cancelled", ""
    paired = False
    try:
        with ((folder / "results.csv").open("w", newline="", encoding="utf-8") as stream,
              (folder / "observations.jsonl").open("w", encoding="utf-8") as observations):
            writer = csv.DictWriter(stream, fieldnames=COLUMNS)
            writer.writeheader()
            stream.flush()
            if not stop.wait(settings.initial_delay):
                cycles = range(1, settings.count + 1) if settings.count else itertools.count(1)
                for sequence in cycles:
                    if stop.is_set():
                        break
                    attempted_at = utcnow().isoformat()
                    snapshot = sample = None
                    try:
                        snapshot = next_frame(camera, stop)
                    except MeasurementError as exc:
                        if stop.is_set():
                            break
                        result = {"status": "CAMERA_UNAVAILABLE", "error": str(exc)}
                    else:
                        sample = engine.capture(snapshot, run_id=run_id, run_sequence=sequence, export=False)
                        if settings.multimodal and sample.color:
                            sample = engine.measure_ethanol(sample, export=False)
                            paired |= bool(sample.ethanol and sample.ethanol["valid"])
                        result = sample_result(sample, settings.multimodal)
                        saved += 1
                    observations.write(json.dumps({"sequence": sequence, "sample": asdict(sample) if sample else None},
                                                  ensure_ascii=False, allow_nan=False) + "\n")
                    observations.flush()
                    writer.writerow({"sequence": sequence, "attempted_at": attempted_at, **result})
                    stream.flush()
                    attempted += 1
                    progress((attempted, saved, sample, snapshot, result))
                    if sequence == settings.count:
                        status = "complete"
                        break
                    if stop.wait(settings.interval):
                        break
        if saved:
            engine.store.export_results(multimodal=paired)
    except Exception as exc:
        status, error = "error", str(exc)
        LOG.exception("Measurement run %s stopped", run_id)
    finally:
        metadata.update(status=status, error=error, finished_at=utcnow().isoformat(), attempted=attempted, saved=saved)
        atomic_write(metadata_path, json_bytes(metadata))
        if (folder / "results.csv").exists():
            try:
                metadata["report"] = build_report(folder, metadata).name
            except (OSError, ValueError, KeyError, TypeError) as exc:
                LOG.exception("Run report failed for %s", run_id)
                metadata["report_error"] = str(exc)
            atomic_write(metadata_path, json_bytes(metadata))
    return folder, metadata
