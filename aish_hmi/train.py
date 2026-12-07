"""Reproduce the color baseline, calibrate PLSR, or train on verified paired data."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import io
from pathlib import Path
from zipfile import ZipFile

import cv2
import joblib
import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             mean_absolute_error, mean_squared_error, precision_score,
                             r2_score, recall_score)
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .citroscan import contract
from .models import (CHANNELS, CITROSCAN_SCHEMA, LIBRARIES, SENSOR_SCHEMA, SENSOR_UNITS,
                     GroupedStack, absorbance, citroscan_features, fusion_matrix, stage_outputs)
from .samples import atomic_write, json_bytes
from .vision import FEATURE_VERSION, LAB_MEAN_RGB, RGB, color_features, get_center_roi, rounded_rgb_lab

BASE = Path(__file__).resolve().parent
LABELS = {"Kuning Pucat", "Kuning Kecoklatan"}
ABSORBANCE_CHANNELS = tuple("A" + key[1:] for key in CHANNELS)


def ann():
    return make_pipeline(StandardScaler(), MLPClassifier(
        hidden_layer_sizes=(8, 4), activation="relu", solver="lbfgs",
        alpha=.01, max_iter=2000, max_fun=30000, random_state=42,
    ))


def logistic():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=42))


def classifier(name):
    return {
        "logistic": logistic,
        "ann": ann,
        "random_forest": lambda: RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=1),
        "gradient_boosting": lambda: GradientBoostingClassifier(random_state=42),
    }[name]()


CLASSIFIERS = ("logistic", "ann", "random_forest", "gradient_boosting")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def deploy(folder, kind, payload, **metadata):
    stream = io.BytesIO()
    joblib.dump(payload, stream, compress=3)
    data = stream.getvalue()
    checksum = sha256(data).hexdigest()
    version_hash = sha256(json_bytes({"artifact": checksum, **metadata})).hexdigest()
    manifest = {
        "kind": kind, "format": 1, "version": f"{kind}-v1-{version_hash[:12]}",
        "libraries": LIBRARIES, "sha256": checksum,
        "trained_at": datetime.now(timezone.utc).isoformat(), **metadata,
    }
    atomic_write(folder / f"{kind}.joblib", data)
    atomic_write(folder / f"{kind}.json", json_bytes(manifest))
    print(manifest["version"], manifest["metrics"])


def folds(y, groups, *, classification=False):
    if len(np.unique(groups)) < 2:
        raise ValueError("Need at least two independent groups")
    for train, test in LeaveOneGroupOut().split(y, y, groups):
        if classification and not np.array_equal(np.unique(y[train]), np.unique(y)):
            raise ValueError(f"Training fold excluding {groups[test[0]]!r} is missing a class")
        yield train, test


def classification_metrics(y, predicted):
    return dict(
        accuracy=accuracy_score(y, predicted), balanced_accuracy=balanced_accuracy_score(y, predicted),
        precision=precision_score(y, predicted, average="macro", zero_division=0),
        recall=recall_score(y, predicted, average="macro", zero_division=0),
        f1=f1_score(y, predicted, average="macro", zero_division=0),
    )


def regression_metrics(y, predicted):
    return dict(mae_pp=mean_absolute_error(y, predicted), rmse_pp=float(np.sqrt(mean_squared_error(y, predicted))),
                r2=r2_score(y, predicted))


def audit_rgb(data, archive):
    group_column = "Konsentrasi_%"
    indexed = data.sort_values("No").copy()
    indexed["image"] = indexed.groupby(group_column).cumcount() + 1
    disagreements = 0
    with ZipFile(archive) as images:
        for _, row in indexed.iterrows():
            level = int(row[group_column])
            group = f"{level}%" if level else "MURNI"
            png = images.read(f"SETDATA/{group}/{row['image']}.png")
            frame = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
            rgb = np.rint(cv2.mean(frame)[:3][::-1])
            disagreements += not np.array_equal(rgb, row[list(RGB)].to_numpy(float))
    return int(disagreements)


def train_color(args):
    data = pd.read_excel(args.workbook, sheet_name="DATA 1126")
    x = data[list(RGB)].to_numpy(float)
    y = data["Label"].to_numpy(str)
    groups = data["Konsentrasi_%"].to_numpy()
    if set(y) != LABELS or not np.isfinite(x).all() or (x < 0).any() or (x > 255).any():
        raise ValueError("Color workbook labels or RGB values do not match DATA 1126")
    disagreement = audit_rgb(data, args.images)
    datasets = {"rgb": x, "lab": rounded_rgb_lab(x)}
    classes = np.unique(y)
    out_of_fold = {name: np.empty((len(y), len(classes))) for name in datasets}
    for train, test in folds(y, groups, classification=True):
        for name, features in datasets.items():
            out_of_fold[name][test] = ann().fit(features[train], y[train]).predict_proba(features[test])
    ensemble = .75 * out_of_fold["rgb"] + .25 * out_of_fold["lab"]
    metrics = {key: classification_metrics(y, classes[np.argmax(value, axis=1)])
               for key, value in {**out_of_fold, "ensemble_75_25": ensemble}.items()}
    deploy(args.output, "color", {k: ann().fit(v, y) for k, v in datasets.items()},
           vision_schema=FEATURE_VERSION, features={"rgb": RGB, "lab": LAB_MEAN_RGB},
           validation="leave-one-concentration-out; macro precision/recall/F1",
           label_source="DATA 1126 provisional spreadsheet labels", rows=len(y),
           deployment_feature="rounded center ROI camera sRGB; training on workbook RGB",
           archive_image_vs_workbook_rgb_disagreements=disagreement, metrics=metrics,
           training_inputs={args.workbook.name: digest(args.workbook), args.images.name: digest(args.images)})


def spectral_data(workbook):
    intensity = pd.read_excel(workbook, sheet_name="Gabungan")
    stored = pd.read_excel(workbook, sheet_name="Data_Absorbansi")
    blank = pd.read_excel(workbook, sheet_name="Referensi_blanko")
    blank = blank.loc[blank.iloc[:, 0].eq("Rata rata I0"), ["I0_" + c[1:] for c in CHANNELS]]
    if len(blank) != 1:
        raise ValueError("Missing or ambiguous workbook blank reference")
    blank = blank.to_numpy(float)[0]
    rows = intensity.merge(stored, on=["ID_Wadah", "Pengukuran Ke-"], validate="one_to_one",
                           how="outer", indicator=True)
    if not rows["_merge"].eq("both").all() or not rows["Ethanol%"].eq(rows["Etanol%"]).all():
        raise ValueError("Mismatch in intensity and absorbance calibration rows")
    measured = absorbance(rows[list(CHANNELS)].to_numpy(float), blank)
    if not np.allclose(measured, rows[list(ABSORBANCE_CHANNELS)].to_numpy(float), atol=1e-7, rtol=0):
        raise ValueError("Workbook absorbance does not match log10(blank / intensity)")
    return rows, blank, measured


def train_ethanol(args):
    rows, blank, x = spectral_data(args.workbook)
    y = rows["Ethanol%"].to_numpy(float)
    groups = rows["ID_Wadah"].str.extract(r"-([ABC])$")[0]
    if groups.isna().any() or not np.isfinite(y).all():
        raise ValueError("Invalid calibration series or concentration")
    groups = groups.to_numpy()
    predicted = np.empty(len(y))
    for train, test in folds(y, groups):
        model = PLSRegression(n_components=2, scale=True).fit(x[train], y[train])
        predicted[test] = model.predict(x[test]).ravel()
    model = PLSRegression(n_components=2, scale=True).fit(x, y)
    deploy(args.output, "ethanol", {"regressor": model}, sensor_schema=SENSOR_SCHEMA,
           sensor_units=SENSOR_UNITS, features=CHANNELS, blank=blank.tolist(),
           valid_range=[float(y.min()), float(y.max())], output_unit="%",
           validation="leave-one-workbook-series-out; nominal ethanol concentration",
           rows=len(y), containers=int(rows["ID_Wadah"].nunique()),
           metrics=regression_metrics(y, predicted),
           training_inputs={args.workbook.name: digest(args.workbook)})


def paired_data(args):
    reserved = {"sample_id", "independent_group", "image_path", "color_label", "ethanol_reference",
                "sensor_quality", *CHANNELS}
    if args.target in reserved:
        raise ValueError("Use a separate verified research target label column")
    data = pd.read_csv(args.pairs, dtype={c: "string" for c in (
        "sample_id", "independent_group", "image_path", "color_label", args.target,
    )})
    for name in ("sample_id", "independent_group", "image_path", "color_label", args.target):
        data[name] = data[name].str.strip()
        if data[name].isna().any() or (data[name] == "").any():
            raise ValueError(f"Missing verified value in {name}")
    if not data["sample_id"].is_unique:
        raise ValueError("Supply one row per verified physical sample")
    if len(set(data["color_label"])) < 2 or len(set(data[args.target])) < 2:
        raise ValueError("The color and fusion targets each need at least two observed classes")
    rows, seen = [], set()
    for file in data["image_path"]:
        frame_path = args.pairs.parent / file
        frame = cv2.imdecode(np.frombuffer(frame_path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError(f"Invalid sample image: {frame_path}")
        if args.roi_size <= 0 or min(frame.shape[:2]) < args.roi_size:
            raise ValueError(f"Training ROI does not fit sample image: {frame_path}")
        key = sha256(frame.tobytes()).digest()
        if key in seen:
            raise ValueError(f"Duplicate camera frame: {frame_path}")
        seen.add(key)
        rows.append(color_features(get_center_roi(frame, args.roi_size)[0]))
    fields = tuple(rows[0])
    camera = np.asarray([[row[key] for key in fields] for row in rows])
    intensity = data[list(CHANNELS)].to_numpy(float)
    if args.sensor_schema == "citroscan":
        sensor_config, calibration_version = contract(args.calibration)
        spectral = citroscan_features(intensity, sensor_config)
        quality = (intensity > 0).mean(axis=1)[:, None]
        calibration_fields = {
            "sensor_schema": CITROSCAN_SCHEMA, "sensor_preprocessing": sensor_config,
            "calibration_version": calibration_version, "quality_feature": "fraction of positive calibrated channels",
        }
    else:
        _, blank, _ = spectral_data(args.calibration)
        spectral = absorbance(intensity, blank)
        quality = data[["sensor_quality"]].to_numpy(float)
        calibration_fields = {
            "sensor_schema": SENSOR_SCHEMA, "blank": blank.tolist(), "quality_feature": "sensor service quality",
            "calibration_sha256": digest(args.calibration),
        }
    ethanol = data["ethanol_reference"].to_numpy(float)
    if not np.isfinite(quality).all() or (quality < 0).any() or (quality > 1).any():
        raise ValueError("Sensor quality must be finite and in [0, 1]")
    if not np.isfinite(ethanol).all():
        raise ValueError("Ethanol references must be finite")
    return Experiment(camera, spectral, quality, data["color_label"].to_numpy(str), ethanol,
                      data[args.target].to_numpy(str), data["independent_group"].to_numpy(str)), fields, calibration_fields


class Experiment:
    def __init__(self, camera, spectral, quality, color, ethanol, target, groups):
        self.camera, self.spectral, self.quality = camera, spectral, quality
        self.color, self.ethanol, self.target, self.groups = color, ethanol, target, groups

    def stages(self, train):
        return (ann().fit(self.camera[train], self.color[train]),
                PLSRegression(n_components=2, scale=True).fit(self.spectral[train], self.ethanol[train]))

    def matrix(self, approach, subset, stage):
        return fusion_matrix(approach, self.camera[subset], self.spectral[subset], self.quality[subset], stage)

    def train_inputs(self, approach, train):
        if approach == "early":
            return self.matrix(approach, train, None)
        stage = np.empty((len(train), len(np.unique(self.color)) + 2))
        for tr, te in folds(self.color[train], self.groups[train], classification=True):
            fit = self.stages(train[tr])
            stage[te] = stage_outputs(*fit, self.camera[train[te]], self.spectral[train[te]])
        return self.matrix(approach, train, stage)

    def test_inputs(self, approach, test, stages):
        stage = None if approach == "early" else stage_outputs(
            *stages, self.camera[test], self.spectral[test],
        )
        return self.matrix(approach, test, stage)

    def fit(self, approach, candidate, train, x):
        y = self.target[train]
        if candidate != "stacking":
            return classifier(candidate).fit(x, y)
        names = ("logistic", "random_forest", "gradient_boosting")
        oof = np.empty((len(train), len(names) * len(np.unique(y))))
        for tr, te in folds(y, self.groups[train], classification=True):
            inner_train, inner_test = train[tr], train[te]
            inner_x = self.train_inputs(approach, inner_train)
            stages = None if approach == "early" else self.stages(inner_train)
            test_x = self.test_inputs(approach, inner_test, stages)
            oof[te] = np.column_stack([classifier(name).fit(inner_x, y[tr]).predict_proba(test_x)
                                      for name in names])
        return GroupedStack([classifier(name).fit(x, y) for name in names], logistic().fit(oof, y))


def train_fusion(args):
    experiment, fields, calibration_fields = paired_data(args)
    y, groups = experiment.target, experiment.groups
    if len(set(groups)) < 4:
        raise ValueError("Four or more verified independent groups are needed for nested evaluation")
    approaches = ("early", "late", "hybrid")
    comparison = []
    for approach in approaches:
        predictions = {name: y.copy() for name in (*CLASSIFIERS, "stacking")}
        for train, test in folds(y, groups, classification=True):
            x = experiment.train_inputs(approach, train)
            stages = None if approach == "early" else experiment.stages(train)
            test_x = experiment.test_inputs(approach, test, stages)
            for name, result in predictions.items():
                result[test] = experiment.fit(approach, name, train, x).predict(test_x)
        for name, result in predictions.items():
            comparison.append({"approach": approach, "classifier": name, **classification_metrics(y, result)})
    table = pd.DataFrame(comparison)
    atomic_write(args.output / "fusion_comparison.csv", table.to_csv(index=False).encode())
    train = np.arange(len(y))
    x = experiment.train_inputs(args.approach, train)
    payload = {"classifier": experiment.fit(args.approach, args.classifier, train, x)}
    if args.approach != "early":
        payload["color_stage"], payload["ethanol_stage"] = experiment.stages(train)
    metrics = next(row for row in comparison if (row["approach"], row["classifier"]) ==
                   (args.approach, args.classifier))
    deploy(args.output, "fusion", payload, approach=args.approach, classifier=args.classifier,
           target=args.target, vision_schema=FEATURE_VERSION, camera_features=fields, roi_size=args.roi_size,
           **calibration_fields, metrics=metrics, rows=len(y),
           validation="nested leave-one-independent-group-out", groups=len(set(groups)),
           training_inputs={args.pairs.name: digest(args.pairs)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(required=True)
    color = modes.add_parser("color")
    color.add_argument("workbook", type=Path)
    color.add_argument("images", type=Path)
    color.set_defaults(train=train_color)
    ethanol = modes.add_parser("ethanol")
    ethanol.add_argument("workbook", type=Path)
    ethanol.set_defaults(train=train_ethanol)
    fusion = modes.add_parser("fusion")
    fusion.add_argument("pairs", type=Path)
    fusion.add_argument("calibration", type=Path)
    fusion.add_argument("--target", required=True)
    fusion.add_argument("--approach", required=True, choices=("early", "late", "hybrid"))
    fusion.add_argument("--classifier", required=True, choices=(*CLASSIFIERS, "stacking"))
    fusion.add_argument("--roi-size", type=int, default=250)
    fusion.add_argument("--sensor-schema", choices=("workbook", "citroscan"), default="workbook")
    fusion.set_defaults(train=train_fusion)
    for mode in (color, ethanol, fusion):
        mode.add_argument("--output", type=Path, default=BASE / "models")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        args.train(args)


if __name__ == "__main__":
    main()

