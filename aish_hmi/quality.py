"""Decision-level quality control for one synchronized measurement cycle."""
from dataclasses import dataclass
import math
import operator

from .color_space import CLASS_NAMES
from .samples import parse_sensor_timestamp

OPERATORS = {"lt": operator.lt, "le": operator.le, "gt": operator.gt, "ge": operator.ge}
DECISIONS = {"LAYAK", "TIDAK LAYAK"}
DEFAULT_MAX_AGE_SECONDS = 30


@dataclass(frozen=True)
class AcceptanceCriteria:
    version: str
    accepted_color_classes: tuple
    ethanol_threshold: float
    ethanol_operator: str
    minimum_color_confidence: float | None = None

    @classmethod
    def parse(cls, config):
        version = config.get("version")
        classes = config.get("accepted_color_classes")
        threshold = config.get("ethanol_threshold")
        comparison = config.get("ethanol_operator")
        maximum = config.get("maximum_ethanol_percentage")
        confidence = config.get("minimum_color_confidence")
        if config.get("fusion_method", "AND") != "AND":
            return None
        if maximum is not None:
            if threshold is not None or comparison is not None:
                return None
            threshold, comparison = maximum, "le"
        if not isinstance(version, str) or not version.strip():
            return None
        if (not isinstance(classes, list) or not classes or
                any(type(c) is not int or c not in CLASS_NAMES for c in classes) or
                not finite_in_range(threshold, 0, 100) or not isinstance(comparison, str) or comparison not in OPERATORS
                or (confidence is not None and not finite_in_range(confidence, 0, 1))):
            return None
        return cls(version.strip(), tuple(classes), float(threshold), comparison, confidence)


def decision_level_fusion(color_pass: bool, ethanol_pass: bool) -> str:
    return "LAYAK" if color_pass and ethanol_pass else "TIDAK LAYAK"


def finite_in_range(value, minimum, maximum):
    return type(value) in (int, float) and minimum <= value <= maximum and math.isfinite(value)


def color_confidence(color):
    color_class, label = color.get("predicted_class"), color.get("predicted_label")
    rgb, lab, probs = (color.get(key) for key in ("rgb", "cielab", "probabilities"))
    if (type(color_class) is not int or CLASS_NAMES.get(color_class) != label or color_class not in CLASS_NAMES
            or not isinstance(rgb, (list, tuple)) or len(rgb) != 3
            or not all(finite_in_range(channel, 0, 255) for channel in rgb)
            or not isinstance(lab, (list, tuple)) or len(lab) != 3
            or not finite_in_range(lab[0], 0, 100)
            or not all(type(value) in (int, float) and math.isfinite(value) for value in lab[1:])
            or not isinstance(probs, (list, tuple)) or len(probs) != len(CLASS_NAMES)
            or not all(finite_in_range(value, 0, 1) for value in probs)
            or not math.isclose(sum(probs), 1, abs_tol=1e-6)
            or probs[color_class] < max(probs)):
        raise ValueError("Hasil warna tidak valid")
    return probs[color_class]


def measurement_time(timestamp, finished, max_age_seconds):
    measured = parse_sensor_timestamp(timestamp)
    age = (finished - measured).total_seconds()
    if age < 0:
        raise ValueError("Timestamp pengukuran di masa depan")
    if age > max_age_seconds:
        raise ValueError("Pengukuran kedaluwarsa")
    return measured


def evaluate_quality(sample_id, measurement_cycle, timestamp, color, ethanol, criteria,
                     *, max_age_seconds=DEFAULT_MAX_AGE_SECONDS, error=None, mismatch=False):
    result = {
        "sample_id": sample_id, "measurement_cycle": measurement_cycle, "timestamp": timestamp,
        "criteria_version": criteria.version if criteria else None,
        "valid": False, "error": error,
        "color_class": None, "color_label": None, "color_confidence": None, "color_status": None,
        "ethanol_percentage": None, "ethanol_status": None,
        "fusion_method": "Decision-Level Fusion", "fusion_logic": "AND", "final_result": None,
        "measurement_status": "INCOMPLETE",
    }
    identities = (sample_id, measurement_cycle)
    readings = [modality for modality in (color, ethanol) if modality is not None]
    if any(not isinstance(m, dict) for m in readings):
        return {**result, "measurement_status": "MEASUREMENT_ERROR", "error": "Format pengukuran tidak valid"}
    if (mismatch or not all(isinstance(value, str) and value.strip() for value in identities)
            or any((m.get("sample_id"), m.get("measurement_cycle")) != identities for m in readings)):
        return {**result, "measurement_status": "SAMPLE_MISMATCH"}

    try:
        finished = parse_sensor_timestamp(timestamp)
        if color is not None and color.get("valid") is True:
            captured = measurement_time(color.get("timestamp"), finished, max_age_seconds)
            result.update(color_class=color["predicted_class"], color_label=color["predicted_label"],
                          color_confidence=color_confidence(color))
        if ethanol is not None and ethanol.get("valid") is True:
            estimated = measurement_time(ethanol.get("timestamp"), finished, max_age_seconds)
            measured = measurement_time(ethanol.get("measurement_timestamp", ethanol["timestamp"]),
                                        finished, max_age_seconds)
            concentration = ethanol.get("ethanol_percentage")
            if not finite_in_range(concentration, 0, 100) or measured > estimated:
                raise ValueError("Hasil etanol tidak valid")
            result["ethanol_percentage"] = concentration
        if error or any(m.get("valid") is not True for m in readings):
            raise ValueError(error or "Pengukuran tidak valid")
        if color is None or ethanol is None:
            return result
        if captured > measured:
            raise ValueError("Pengukuran etanol mendahului pengambilan gambar")
    except (KeyError, TypeError, ValueError) as exc:
        return {**result, "measurement_status": "MEASUREMENT_ERROR", "error": str(exc)}
    if criteria is None:
        return {**result, "measurement_status": "CONFIGURATION_REQUIRED"}

    color_pass = result["color_class"] in criteria.accepted_color_classes
    if criteria.minimum_color_confidence is not None:
        color_pass = color_pass and result["color_confidence"] >= criteria.minimum_color_confidence
    ethanol_pass = OPERATORS[criteria.ethanol_operator](concentration, criteria.ethanol_threshold)
    result.update(
        color_status="PASS" if color_pass else "FAIL", ethanol_status="PASS" if ethanol_pass else "FAIL",
        final_result=decision_level_fusion(color_pass, ethanol_pass), measurement_status="COMPLETE", valid=True,
    )
    return result
