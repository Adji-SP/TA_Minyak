"""Sample identity, sensor transport and traceable measurement storage."""
import csv
import io
import json
import logging
import math
import os
import re
import sqlite3
import tempfile
import time
import uuid
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import cv2

from .color_space import REFERENCE_LAB, RGB
from .models import CHANNELS, CITROSCAN_SCHEMA, SENSOR_SCHEMA, SENSOR_UNITS, MeasurementError, SampleMismatch, vector
from .vision import LAB, RGB_MEAN, utcnow

LOG = logging.getLogger(__name__)


def atomic_write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            stream.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def json_bytes(data):
    return (json.dumps(data, allow_nan=False, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def parse_sensor_timestamp(value):
    try:
        measured = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if measured.utcoffset() is None:
            raise ValueError
        return measured
    except (AttributeError, TypeError, ValueError) as exc:
        raise MeasurementError("Timestamp sensor tidak valid") from exc


@dataclass
class SampleSession:
    sample_id: str
    captured_at: str
    image: str
    frame_width: int
    frame_height: int
    camera_settings: dict
    measurement_cycle: str = ""
    roi: tuple = ()
    features: dict | None = None
    image_quality: dict | None = None
    color: dict | None = None
    reading: dict | None = None
    ethanol: dict | None = None
    fusion: dict | None = None
    qc: dict | None = None
    color_error: str = ""
    ethanol_error: str = ""
    fusion_error: str = ""
    run_id: str | None = None
    run_sequence: int | None = None

    @property
    def validity(self):
        if self.qc and self.qc["valid"]:
            return "valid"
        if self.fusion and self.ethanol and self.color:
            return "valid"
        if self.image_quality and not self.image_quality["valid"]:
            return "invalid_image"
        if self.ethanol_error:
            return "invalid_sensor_or_model"
        return "incomplete"


class SampleStore:
    COLUMNS = ("ID_Sampel", "Timestamp", "File_Gambar", "ROI", *RGB_MEAN, *LAB,
               "Kelas_Warna", "Probabilitas_Warna", "Estimasi_Etanol_Persen",
               "Timestamp_Sensor", "Timestamp_Prediksi_Etanol", "Kelas_Multimodal",
               "Probabilitas_Multimodal", "Validitas", "Versi_Model", "File_Metadata",
               "Siklus_Pengukuran", "Versi_Kriteria", "Status_Warna", "Status_Etanol", "Hasil_QC", "Error_QC",
               "Status_Pengukuran",
               *RGB, *REFERENCE_LAB)

    def __init__(self, root):
        self.root = root
        self.database = root / "data" / "samples.sqlite3"
        self.database.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.execute("CREATE TABLE IF NOT EXISTS counter (key INTEGER PRIMARY KEY, value INTEGER NOT NULL)")
            db.execute("""CREATE TABLE IF NOT EXISTS sessions (
                id INTEGER PRIMARY KEY, metadata TEXT NOT NULL
            )""")
            db.execute("""CREATE TABLE IF NOT EXISTS saved_multimodal (
                id INTEGER PRIMARY KEY, metadata TEXT NOT NULL
            )""")
            db.execute("INSERT OR IGNORE INTO counter VALUES (1, ?)", (self._legacy_counter(),))
            if db.execute("SELECT 1 FROM sessions LIMIT 1").fetchone():
                for kind in ("warna", "multimodal"):
                    for (payload,) in self._rows(db, kind):
                        self._project_metadata(payload, kind)
                    self._export(db, kind)

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.database, timeout=8, isolation_level=None)
        try:
            db.execute("BEGIN IMMEDIATE")
            yield db
            db.commit()
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()

    def _legacy_counter(self):
        files = (*self.database.parent.glob("hasil_*.csv"), *self.root.glob("captures/*"))
        found = [0]
        counter = self.database.parent / "sample_counter.txt"
        if counter.exists():
            try:
                raw = counter.read_text(encoding="utf-8-sig").strip()
                if raw:
                    found.append(int(raw))
            except (OSError, UnicodeError, ValueError):
                LOG.warning("Legacy counter unreadable; recovering from existing CSVs and images")
        for file in files:
            stem = file.stem if file.suffix.lower() != ".csv" else file.read_text(encoding="utf-8-sig")
            found.extend(int(match) for match in re.findall(r"\bS(\d+)(?=\b|_)", stem.replace("_", " ")))
        return max(found)

    def start(self, snapshot):
        with self.connect() as db:
            number = db.execute("SELECT value FROM counter WHERE key=1").fetchone()[0] + 1
            db.execute("UPDATE counter SET value=? WHERE key=1", (number,))
        height, width = snapshot.frame.shape[:2]
        return SampleSession(f"S{number:03d}", snapshot.timestamp.isoformat(), f"captures/S{number:03d}.png",
                             width, height, snapshot.settings, measurement_cycle=f"{number:03d}")

    def preserve_frame(self, session, frame):
        success, png = cv2.imencode(".png", frame, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        if not success:
            raise OSError("Gambar sampel tidak dapat dikodekan")
        atomic_write(self.root / session.image, png.tobytes())

    def save(self, session, multimodal=False, *, export=True):
        record = {**asdict(session), "validity": session.validity}
        payload = json_bytes(record)
        number = int(session.sample_id[1:])
        # Commit the canonical record first. CSV and JSON are recoverable exports.
        with self.connect() as db:
            db.execute("INSERT OR REPLACE INTO sessions VALUES (?, ?)", (number, payload.decode()))
            if multimodal:
                db.execute("INSERT OR REPLACE INTO saved_multimodal VALUES (?, ?)", (number, payload.decode()))
        with self.connect() as db:
            for kind in (("warna", "multimodal") if multimodal else ("warna",)):
                current = self._rows(db, kind, number).fetchone()[0]
                self._project_metadata(current, kind)
                if export:
                    self._export(db, kind)

    def export_results(self, *, multimodal):
        with self.connect() as db:
            self._export(db, "warna")
            if multimodal:
                self._export(db, "multimodal")

    @staticmethod
    def _rows(db, kind, number=None):
        query = {
            "warna": "SELECT metadata FROM sessions WHERE id=COALESCE(?, id) ORDER BY id",
            "multimodal": "SELECT metadata FROM saved_multimodal WHERE id=COALESCE(?, id) ORDER BY id",
        }
        return db.execute(query[kind], (number,))

    @staticmethod
    def _metadata_path(sample_id, kind):
        suffix = "_multimodal" if kind == "multimodal" else ""
        return f"data/samples/{sample_id}{suffix}.json"

    def _project_metadata(self, payload, kind):
        sample_id = json.loads(payload)["sample_id"]
        path = self.root / self._metadata_path(sample_id, kind)
        data = payload.encode()
        if not path.exists() or path.read_bytes() != data:
            atomic_write(path, data)

    def _export(self, db, kind):
        path = self.root / "data" / f"hasil_{kind}.csv"
        version = 2
        stem = path.stem
        while path.exists():
            with path.open(encoding="utf-8-sig", newline="") as stream:
                if tuple(next(csv.reader(stream), ())) == self.COLUMNS:
                    break
            path = path.with_stem(f"{stem}_v{version}")
            version += 1
        rows = self._rows(db, kind)
        stream = io.StringIO(newline="")
        writer = csv.writer(stream)
        writer.writerow(self.COLUMNS)
        for (row,) in rows:
            record = json.loads(row)
            features = record["features"] or {}
            color, ethanol, fusion = (record[key] or {} for key in ("color", "ethanol", "fusion"))
            selected, reading = color.get("selected", {}), record["reading"] or {}
            qc = record.get("qc") or {}
            sample_id = record["sample_id"]
            legacy_qc_result = qc.get("multimodal", {}).get("final_result")
            legacy_decision = legacy_qc_result in ("LAYAK", "TIDAK LAYAK")
            writer.writerow([
                sample_id, record["captured_at"], record["image"], json.dumps(record["roi"]),
                *(features.get(name) for name in RGB_MEAN + LAB),
                selected.get("label"), selected.get("probability"), ethanol.get("value"),
                reading.get("timestamp"), ethanol.get("timestamp"), fusion.get("label"),
                fusion.get("probability"), record["validity"], json.dumps({
                    name: result.get("model_version")
                    for name, result in (("color", color), ("ethanol", ethanol), ("fusion", fusion))
                }), self._metadata_path(sample_id, kind),
                record.get("measurement_cycle"), qc.get("criteria_version"),
                qc.get("color_status", qc.get("color", {}).get("status")),
                qc.get("ethanol_status", qc.get("ethanol", {}).get("status")),
                qc.get("final_result", legacy_qc_result if legacy_decision else None), qc.get("error"),
                qc.get("measurement_status", "COMPLETE" if legacy_decision else legacy_qc_result),
                *(features.get(name) for name in RGB + REFERENCE_LAB),
            ])
        atomic_write(path, stream.getvalue().encode("utf-8"))


class JsonSensorAdapter:
    """One atomic request and response file per prediction attempt."""

    def __init__(self, directory, limits, *, schema=SENSOR_SCHEMA, units=SENSOR_UNITS):
        self.directory = directory
        self.limits = limits
        self.schema = schema
        self.units = units

    def acquire(self, session, model_version, stop, *, acquisition_settings=None, timeout=None):
        request_id = uuid.uuid4().hex
        started = utcnow()
        request = {
            "sample_id": session.sample_id, "request_id": request_id,
            "measurement_cycle": session.measurement_cycle,
            "capture_timestamp": session.captured_at, "requested_at": started.isoformat(),
            "schema": self.schema, "units": self.units, "calibration_version": model_version,
        }
        if acquisition_settings is not None:
            request["acquisition_settings"] = acquisition_settings
        atomic_write(self.directory / "requests" / f"{request_id}.json", json_bytes(request))
        response = self.directory / "responses" / f"{request_id}.json"
        deadline = time.monotonic() + (self.limits["timeout_seconds"] if timeout is None else timeout)
        while time.monotonic() < deadline and not stop.is_set():
            try:
                data = json.loads(response.read_text(encoding="utf-8"))
            except FileNotFoundError:
                stop.wait(0.1)
                continue
            except (UnicodeError, ValueError) as exc:
                raise MeasurementError("Berkas respons sensor tidak valid") from exc
            return self.validate(data, request, started)
        raise MeasurementError("Tidak ada respons sensor untuk sampel ini")

    def validate(self, data, request, started):
        identity = ("sample_id", "measurement_cycle", "request_id")
        if not isinstance(data, dict):
            raise MeasurementError("Respons sensor tidak valid")
        if any(data.get(k) != request.get(k) for k in identity):
            raise SampleMismatch("Respons sensor tidak cocok dengan sampel atau siklus")
        calibration = ("schema", "units", "calibration_version")
        if any(data.get(k) != request[k] for k in calibration):
            raise MeasurementError("Respons sensor tidak cocok dengan kalibrasi")
        keys = (*identity, *calibration)
        measured = parse_sensor_timestamp(data.get("timestamp"))
        age = (utcnow() - measured).total_seconds()
        if measured < started or not 0 <= age <= self.limits["max_age_seconds"]:
            raise MeasurementError("Data sensor kedaluwarsa atau waktu sensor tidak sinkron")
        if data.get("valid") is not True:
            if self.schema == CITROSCAN_SCHEMA and isinstance(data.get("error"), str):
                raise MeasurementError(data["error"])
            raise MeasurementError("Pembacaan sensor tidak valid")
        quality = data.get("quality")
        production = self.schema == CITROSCAN_SCHEMA
        if (quality is not None or not production) and (
                type(quality) not in (int, float) or not math.isfinite(quality) or not 0 <= quality <= 1):
            raise MeasurementError("Skor kualitas sensor tidak valid")
        source = data.get("source_version")
        if not isinstance(source, str) or not source.strip():
            raise MeasurementError("Versi layanan sensor tidak tersedia")
        features = vector(data.get("features"), CHANNELS)
        if (features < 0).any() or (not production and (features == 0).any()):
            raise MeasurementError("Intensitas sensor di luar rentang")
        reading = {**{k: data.get(k) for k in keys}, "timestamp": measured.isoformat(),
                   "features": dict(zip(CHANNELS, map(float, features))), "quality": quality,
                   "source_version": source, "valid": True}
        if production:
            if "acquisition_settings" in request:
                if data.get("acquisition_settings") != request["acquisition_settings"]:
                    raise MeasurementError("Pengaturan akuisisi sensor tidak cocok")
                reading["acquisition_settings"] = data["acquisition_settings"]
            else:
                reading["plsr"] = data.get("plsr")
        return reading

