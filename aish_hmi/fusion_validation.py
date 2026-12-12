"""Evaluate workbook reference simulations or independently labeled physical pairs."""
import argparse
from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from .color_space import CLASS_NAMES
from .hmi import load_config
from .quality import AcceptanceCriteria, DECISIONS, evaluate_quality, finite_in_range
from .samples import atomic_write, json_bytes

BASE = Path(__file__).resolve().parent
QC_CLASSES = ["TIDAK LAYAK", "LAYAK"]


def write_results(output, report, table, concentration):
    decision = table["final_result"].fillna(table["measurement_status"])
    grouped = (table.assign(outcome=decision).groupby([concentration, "outcome"])
               .size().rename("count").reset_index())
    atomic_write(output / "report.json", json_bytes(report))
    atomic_write(output / "decisions_by_concentration.csv", grouped.to_csv(index=False).encode())


def simulate(args):
    config = load_config(args.config)
    criteria = AcceptanceCriteria.parse(config["qc"])
    records = pd.read_excel(args.workbook, sheet_name="DATA 1126").set_index("No")
    scores = pd.read_csv(args.predictions)
    predictions = scores.loc[scores["model"].eq(args.member)].set_index("record")
    if not records.index.is_unique or not predictions.index.is_unique or set(records.index) != set(predictions.index):
        raise ValueError("The selected out-of-fold predictions must cover the workbook once")
    predictions = predictions.loc[records.index]
    if (not np.array_equal(records["Numerik"], predictions["label"])
            or not np.array_equal(records["Konsentrasi_%"], predictions["concentration"])):
        raise ValueError("The saved predictions differ from the workbook target or concentration")
    results = []
    for number, row in records.iterrows():
        prediction = predictions.loc[number]
        sample, cycle = f"SIM-{number}", str(number)
        identity = {"sample_id": sample, "measurement_cycle": cycle, "valid": True}
        color_class = int(prediction["predicted"])
        color = {**identity, "timestamp": "2000-01-01T00:00:00Z",
                 "rgb": [float(row[c]) for c in ("R", "G", "B")],
                 "cielab": [float(row[c]) for c in ("L_star", "a_star", "b_star")],
                 "predicted_class": color_class, "predicted_label": CLASS_NAMES[color_class],
                 "probabilities": [float(prediction[f"probability_{name}"])
                                   for name in ("kuning_pucat", "kuning_kecoklatan")]}
        reference = float(row["Konsentrasi_%"])
        ethanol = {**identity, "timestamp": "2000-01-01T00:00:01Z", "ethanol_percentage": reference}
        qc = evaluate_quality(sample, cycle, "2000-01-01T00:00:02Z", color, ethanol, criteria,
                              max_age_seconds=config["qc"]["max_measurement_age_seconds"])
        results.append({"reference_ethanol_percentage": reference, **qc})
    table = pd.DataFrame(results)
    workbook_plsr = json.loads((BASE / "models" / "ethanol.json").read_text(encoding="utf-8"))
    report = {
        "mode": "SIMULATION_ONLY", "ethanol_input": "DATA 1126 nominal reference concentration",
        "color_member": args.member, "rows": len(table), "criteria_configured": criteria is not None,
        "color_label_agreement_accuracy": float(accuracy_score(records["Numerik"], predictions["predicted"])),
        "qc_metrics": None, "qc_metrics_reason": "Independent QC reference labels were unavailable",
        "simulated_ethanol_metrics": None,
        "separate_workbook_plsr_validation": {
            "method": workbook_plsr["validation"], "mae_pp": workbook_plsr["metrics"]["mae_pp"],
            "rmse_pp": workbook_plsr["metrics"]["rmse_pp"],
        },
    }
    write_results(args.output, report, table, "reference_ethanol_percentage")
    return report


def physical(args):
    pairs = pd.read_csv(args.references, dtype={"sample_id": str, "measurement_cycle": str})
    identifiers = ["sample_id", "measurement_cycle"]
    if pairs.empty or pairs[identifiers].isna().any().any() or pairs.duplicated(identifiers).any():
        raise ValueError("Provide one independent reference row per sample and cycle")
    records = {}
    for path in args.records.glob("*.json"):
        if path.name.endswith("_multimodal.json"):
            continue
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("measurement_cycle"):
            records[(record["sample_id"], record["measurement_cycle"])] = record

    truth, predicted, errors, rows = [], [], [], []
    for _, reference in pairs.iterrows():
        identity = tuple(reference[key] for key in identifiers)
        record = records.get(identity)
        if record is None:
            raise ValueError(f"No captured record for {identity}")
        qc, color, ethanol = (record.get(name) or {} for name in ("qc", "color", "ethanol"))
        reference_value = float(reference["reference_ethanol_percentage"])
        if not finite_in_range(reference_value, 0, 100):
            raise ValueError(f"Invalid independent ethanol reference for {identity}")
        reference_label = reference.get("reference_qc_label")
        if pd.notna(reference_label) and reference_label not in DECISIONS:
            raise ValueError(f"Invalid independent QC label for {identity}")
        decision, status = qc.get("final_result"), qc.get("measurement_status") or "INCOMPLETE"
        def same(measurement):
            return tuple(measurement.get(key) for key in identifiers) == identity
        ethanol_value = ethanol.get("ethanol_percentage")
        ethanol_valid = (ethanol.get("valid") is True and same(ethanol)
                         and finite_in_range(ethanol_value, 0, 100))
        if ethanol_valid:
            errors.append(ethanol_value - reference_value)
        if (qc.get("valid") is not True or not same(qc) or not ethanol_valid
                or color.get("valid") is not True or not same(color) or status != "COMPLETE"):
            decision = None
            if status == "COMPLETE":
                status = "MEASUREMENT_ERROR"
        if decision in DECISIONS and reference_label in DECISIONS:
            truth.append(reference_label)
            predicted.append(decision)
        rows.append({"reference_ethanol_percentage": reference_value, "final_result": decision,
                     "measurement_status": status})
    report = {"mode": "PHYSICAL_INDEPENDENT_REFERENCES", "reference_pairs": len(pairs),
              "qc_pairs_scored": len(truth), "ethanol_pairs_scored": len(errors),
              "qc_metrics": None, "ethanol_metrics": None}
    if truth:
        precision, recall, f1, _ = precision_recall_fscore_support(
            truth, predicted, average="binary", pos_label="LAYAK", zero_division=0,
        )
        report["qc_metrics"] = {"accuracy": float(accuracy_score(truth, predicted)), "positive_class": "LAYAK",
                                "precision": float(precision), "recall": float(recall), "f1": float(f1),
                                "class_order": QC_CLASSES,
                                "confusion_matrix": confusion_matrix(truth, predicted, labels=QC_CLASSES).tolist()}
    if errors:
        report["ethanol_metrics"] = {"mae_pp": float(np.abs(errors).mean()),
                                     "rmse_pp": float(np.sqrt(np.square(errors).mean()))}
    write_results(args.output, report, pd.DataFrame(rows), "reference_ethanol_percentage")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(required=True)
    simulation = modes.add_parser("simulate")
    simulation.add_argument("workbook", type=Path)
    simulation.add_argument("--predictions", type=Path,
                            default=BASE / "experiments" / "color_research" / "predictions.csv")
    simulation.add_argument("--member", default="lbfgs_rgb")
    simulation.add_argument("--config", type=Path)
    simulation.set_defaults(run=simulate)
    paired = modes.add_parser("paired")
    paired.add_argument("records", type=Path, help="Production state data/samples directory")
    paired.add_argument("references", type=Path, help="Independent sample/cycle reference CSV")
    paired.set_defaults(run=physical)
    for mode in (simulation, paired):
        mode.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(args.run(args), indent=2))


if __name__ == "__main__":
    main()
