"""Train Adam ANNs and optionally compare with L-BFGS and soft voting."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .color_space import CLASS_NAMES, FEATURE_SETS, REFERENCE_LAB, research_features
from .samples import atomic_write
from .train import BASE, LABELS, ann, audit_rgb, classification_metrics, deploy, digest, folds
from .vision import FEATURE_VERSION, LAB_MEAN_RGB, RGB, rounded_rgb_lab

FEATURES = {"rgb": RGB, "lab": LAB_MEAN_RGB, "rgb_lab": RGB + LAB_MEAN_RGB}
WEIGHTED = "ensemble_learned"
EQUAL = "ensemble_equal"
HISTORICAL = "ensemble_lbfgs_75_25"
CLASSES = np.asarray(sorted(LABELS))
GROUP = "Konsentrasi_%"
PARAMETERS = {
    "hidden_layer_sizes": (8, 4),
    "activation": "relu",
    "solver": "adam",
    "learning_rate_init": 0.001,
    "batch_size": 32,
    "alpha": 0.01,
    "random_seed": 42,
}


class EpochFit:
    def __init__(self, x, y):
        self.scaler = StandardScaler().fit(x)
        self.x = self.scaler.transform(x)
        self.y = y
        self.classes = class_order(y)
        params = PARAMETERS.copy()
        # A persistent RNG gives a reproducible but different shuffle each epoch.
        rng = np.random.RandomState(params.pop("random_seed"))
        self.estimator = MLPClassifier(**params, random_state=rng)

    def step(self):
        self.estimator.partial_fit(self.x, self.y, classes=self.classes)

    def score(self, data=None):
        x, y = (self.x, self.y) if data is None else data
        return totals(y, self.estimator.predict_proba(x))

    def as_pipeline(self):
        return make_pipeline(self.scaler, self.estimator)


def class_order(y):
    return np.array([0, 1]) if y.dtype.kind in "iu" else CLASSES


def totals(y, probs):
    indices = np.searchsorted(class_order(y), y)
    selected = probs[np.arange(len(y)), indices]
    loss = -np.log(np.clip(selected, np.finfo(float).eps, 1)).sum()
    correct = (probs.argmax(axis=1) == indices).sum()
    return np.asarray([loss, correct, len(y)])


def add_history(history, context, phase, epoch, train, validation=None):
    history.append({
        **context, "phase": phase, "epoch": epoch,
        "train_log_loss": train[0] / train[2], "train_accuracy": train[1] / train[2],
        "validation_log_loss": validation[0] / validation[2] if validation is not None else None,
        "validation_accuracy": validation[1] / validation[2] if validation is not None else None,
    })


def select_epoch(x, y, groups, splits, args, history, context):
    partitions = []
    for train, validation in splits:
        if len(set(y[train])) != 2:
            raise ValueError("Inner training fold is missing a class")
        fit = EpochFit(x[train], y[train])
        partitions.append((fit, (fit.scaler.transform(x[validation]), y[validation])))
    best_epoch, best_loss = 0, np.inf
    inner_oof = np.empty((len(y), len(CLASSES)))
    for epoch in range(1, args.max_epochs + 1):
        train_stats, val_stats = np.zeros(3), np.zeros(3)
        for (_, validation_idx), (fit, validation) in zip(splits, partitions):
            fit.step()
            train_stats += fit.score()
            probs = fit.estimator.predict_proba(validation[0])
            inner_oof[validation_idx] = probs
            val_stats += totals(validation[1], probs)
        add_history(history, context, "inner_selection", epoch, train_stats, val_stats)
        loss = val_stats[0] / val_stats[2]
        if loss < best_loss - 1e-6:
            best_epoch, best_loss = epoch, loss
            best_oof = inner_oof.copy()
        if epoch - best_epoch >= args.patience:
            break
    if best_epoch == 0:
        raise ValueError("No finite validation loss")
    return {
        "selected_epoch": best_epoch, "selection_epochs_run": epoch,
        "best_inner_validation_log_loss": best_loss,
        "inner_single_class_validation_folds": sum(len(set(y[val])) == 1 for _, val in splits),
        "training_groups": ",".join(f"{g:g}" for g in np.unique(groups)),
    }, best_oof


def fit_selected(x, y, groups, splits, args, history, context):
    started = perf_counter()
    selection, validation_probs = select_epoch(x, y, groups, splits, args, history, context)
    fit = EpochFit(x, y)
    for epoch in range(1, selection["selected_epoch"] + 1):
        fit.step()
        add_history(history, context, "refit", epoch, fit.score())
    return fit.as_pipeline(), {**context, **selection, "training_seconds": perf_counter() - started}, validation_probs


def inner_folds(y, groups):
    if len(set(groups)) < 3:
        raise ValueError("Epoch selection needs at least three training concentration groups")
    splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)
    return list(splitter.split(y, y, groups))


def write_table(folder, name, rows):
    csv = pd.DataFrame(rows).to_csv(index=False, float_format="%.9g")
    atomic_write(folder / f"{name}.csv", csv.encode("utf-8"))


def fit_models(datasets, y, groups, splits, args, history, selections, held_out):
    models, inner_oof = {}, {}
    for name, x in datasets.items():
        context = {"model": name, "outer_test_concentration": held_out}
        if name.startswith("lbfgs_"):
            probs = np.empty((len(y), len(CLASSES)))
            for tr, val in splits:
                probs[val] = ann().fit(x[tr], y[tr]).predict_proba(x[val])
            models[name] = ann().fit(x, y)
            inner_oof[name] = probs
        else:
            model, selection, probs = fit_selected(x, y, groups, splits, args, history, context)
            models[name] = model
            inner_oof[name] = probs
            selections.append(selection)
    return models, inner_oof


def learn_weights(y, predictions, regularization=0):
    """Minimize inner validation log loss on the simplex of model weights."""
    matrix = np.stack(list(predictions.values()), axis=2)
    truth = matrix[np.arange(len(y)), np.searchsorted(class_order(y), y)]
    count = truth.shape[1]
    uniform = np.full(count, 1 / count)

    def objective(weights):
        correct_probability = np.clip(truth @ weights, 1e-12, 1)
        return -np.log(correct_probability).mean() + regularization * np.square(weights - uniform).sum()

    fit = minimize(objective, uniform, method="SLSQP", bounds=[(0, 1)] * count,
                   constraints={"type": "eq", "fun": lambda w: w.sum() - 1},
                   options={"ftol": 1e-10, "maxiter": 500})
    if not fit.success or not np.isfinite(fit.x).all() or not np.isclose(fit.x.sum(), 1):
        raise ValueError(f"Ensemble weight optimization failed: {fit.message}")
    weights = np.clip(fit.x, 0, 1)
    return dict(zip(predictions, map(float, weights / weights.sum())))


def combine_probabilities(predictions, weights):
    return sum(weight * predictions[name] for name, weight in weights.items())


def write_comparison(args, data, y, groups, oof):
    predictions, per_group, metrics = [], [], {}
    classes = class_order(y)
    brown = 1 if args.research else 0
    for name, probs in oof.items():
        predicted = classes[probs.argmax(axis=1)]
        if args.research:
            predicted = (probs[:, 1] >= .5).astype(int)
        loss, _, count = totals(y, probs)
        metrics[name] = {**classification_metrics(y, predicted), "log_loss": float(loss / count)}
        for i, record in enumerate(data["No"]):
            predictions.append({
                "model": name, "record": record, "concentration": groups[i],
                "label": y[i], "predicted": predicted[i],
                "probability_kuning_kecoklatan": probs[i, brown], "probability_kuning_pucat": probs[i, 1 - brown],
            })
        for group in np.unique(groups):
            mask = groups == group
            per_group.append({
                "model": name, "concentration": group, "samples": int(mask.sum()),
                "correct": int((predicted[mask] == y[mask]).sum()),
                "accuracy": float((predicted[mask] == y[mask]).mean()),
            })
    write_table(args.output, "predictions", predictions)
    write_table(args.output, "per_concentration", per_group)
    write_table(args.output, "metrics", [{"model": name, **values} for name, values in metrics.items()])
    if args.research:
        write_table(args.output, "confusion_matrices", [
            {"model": name, "actual": actual, "predicted": guess, "count": int(count[actual, guess])}
            for name, p in oof.items()
            for count in [confusion_matrix(y, (p[:, 1] >= .5).astype(int), labels=[0, 1])]
            for actual in (0, 1) for guess in (0, 1)
        ])
    return metrics


def research_presets(y, predictions):
    presets = {}
    for solver, prefix in (("adam", ""), ("lbfgs", "lbfgs_")):
        six = {prefix + name: predictions[prefix + name] for name in FEATURE_SETS}
        candidates = {
            "equal": {name: 1 / 6 for name in six},
            "top_three": {prefix + name: 1 / 3 for name in ("rgb", "lab", "rgb_lab")},
            "fixed": {prefix + "rgb": .6, prefix + "lab": .2, prefix + "rgb_lab": .2},
            "weighted": learn_weights(y, six, regularization=.01),
        }
        presets[solver] = {name: {"weights": weights, "metric_key": f"{solver}_{name}"}
                           for name, weights in candidates.items()}
    return presets


def research_weight_rows(presets, held_out):
    return [{"outer_test_concentration": held_out, "solver": solver, "mode": mode, "member": member, "weight": weight}
            for solver, modes in presets.items() for mode, spec in modes.items()
            for member, weight in spec["weights"].items()]


def train(args):
    data = pd.read_excel(args.workbook, sheet_name="DATA 1126").sort_values("No").reset_index(drop=True)
    x = data[list(RGB)].to_numpy(float)
    y = data["Label"].to_numpy(str)
    groups = data[GROUP].to_numpy(float)
    valid_labels = data["Numerik"].eq(data["Label"].map({"Kuning Pucat": 0, "Kuning Kecoklatan": 1}))
    if (set(y) != LABELS or not valid_labels.all() or not np.isfinite(x).all()
            or (x < 0).any() or (x > 255).any() or not np.isfinite(groups).all()):
        raise ValueError("Invalid RGB values, concentration groups or label mapping in DATA 1126")
    if audit_rgb(data, args.images):
        raise ValueError("Workbook RGB values do not match the rounded means of the archived images")
    columns = dict(FEATURES)
    extra_metadata = {}
    if args.research:
        y = data["Numerik"].to_numpy(int)
        computed = research_features(x)
        reference_lab = np.column_stack([computed[name] for name in REFERENCE_LAB])
        lab_error = np.abs(reference_lab - data[["L_star", "a_star", "b_star"]].to_numpy(float))
        if not np.isfinite(lab_error).all() or lab_error.max() > 1e-7:
            raise ValueError(f"Workbook CIELAB disagrees with the reference conversion: {lab_error.max():g}")
        columns = dict(FEATURE_SETS)
        datasets = {name: np.column_stack([computed[key] for key in keys]) for name, keys in columns.items()}
        extra_metadata = {
            "class_names": CLASS_NAMES, "target": "Numerik", "preprocessing": "rounded sRGB, D65 2° reference CIELAB, linear chromaticity, HSV H/S in [0, 1]",
            "workbook_lab_max_absolute_error": dict(zip(REFERENCE_LAB, map(float, lab_error.max(axis=0)))),
            "training_domain": {k: [float(computed[k].min()), float(computed[k].max())] for k in RGB + REFERENCE_LAB},
        }
    else:
        lab = rounded_rgb_lab(x)
        datasets = {"rgb": x, "lab": lab, "rgb_lab": np.column_stack((x, lab))}
    if args.compare_solvers:
        datasets.update({f"lbfgs_{name}": arr for name, arr in datasets.items()})
        columns.update({f"lbfgs_{name}": features for name, features in columns.items()})
    methods = list(datasets)
    if args.research:
        methods.extend(f"{solver}_{mode}" for solver in ("adam", "lbfgs")
                       for mode in ("equal", "top_three", "fixed", "weighted"))
    elif args.compare_solvers:
        methods.extend((EQUAL, WEIGHTED, HISTORICAL))
    oof = {name: np.empty((len(y), len(CLASSES))) for name in methods}
    history, selections, fold_weights = [], [], []
    for tr, te in folds(y, groups, classification=True):
        held_out = float(groups[te[0]])
        inputs = {name: values[tr] for name, values in datasets.items()}
        models, val_probs = fit_models(inputs, y[tr], groups[tr], inner_folds(y[tr], groups[tr]), args,
                                       history, selections, held_out)
        test_probs = {name: model.predict_proba(datasets[name][te]) for name, model in models.items()}
        if args.research:
            presets = research_presets(y[tr], val_probs)
            fold_weights.extend(research_weight_rows(presets, held_out))
            for modes in presets.values():
                for spec in modes.values():
                    test_probs[spec["metric_key"]] = combine_probabilities(test_probs, spec["weights"])
        elif args.compare_solvers:
            weights = learn_weights(y[tr], val_probs)
            fold_weights.append({"outer_test_concentration": held_out, **weights})
            test_probs[WEIGHTED] = combine_probabilities(test_probs, weights)
            test_probs[EQUAL] = combine_probabilities(test_probs, {name: 1 / len(models) for name in models})
            test_probs[HISTORICAL] = combine_probabilities(test_probs, {"lbfgs_rgb": .75, "lbfgs_lab": .25})
        for name, probs in test_probs.items():
            oof[name][te] = probs
        print(f"Held out {held_out:g}% | completed {len(methods)} methods", flush=True)
    model_bundle, full_probs = fit_models(datasets, y, groups, inner_folds(y, groups), args,
                                           history, selections, "full_data")
    final_epochs = {row["model"]: row["selected_epoch"] for row in selections
                    if row["outer_test_concentration"] == "full_data"}
    ensemble_metadata = {}
    if args.research:
        presets = research_presets(y, full_probs)
        fold_weights.extend(research_weight_rows(presets, "full_data"))
        write_table(args.output, "ensemble_weights", fold_weights)
        ensemble_metadata = {"ensemble_presets": presets,
                             "weight_selection": "grouped inner out-of-fold log loss plus 0.01 squared distance from equal weights"}
    elif args.compare_solvers:
        full_weights = learn_weights(y, full_probs)
        fold_weights.append({"outer_test_concentration": "full_data", **full_weights})
        write_table(args.output, "ensemble_weights", fold_weights)
        ensemble_metadata = {"ensemble_weights": full_weights,
                             "weight_selection": "simplex log-loss minimization on inner out-of-fold predictions"}
    write_table(args.output, "learning_curves", history)
    write_table(args.output, "selected_epochs", selections)
    metrics = write_comparison(args, data, y, groups, oof)
    deploy(
        args.output, "color", model_bundle, vision_schema=FEATURE_VERSION, features=columns,
        validation="outer leave-one-concentration-out; inner three stratified group folds select epoch by log loss",
        label_source="DATA 1126 provisional spreadsheet labels", rows=len(y),
        training_inputs={args.workbook.name: digest(args.workbook), args.images.name: digest(args.images)},
        training_parameters={**PARAMETERS, "max_epochs": args.max_epochs, "patience": args.patience},
        selected_epochs=final_epochs, metrics=metrics,
        **ensemble_metadata, **extra_metadata,
    )


def positive_int(value):
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", type=Path)
    parser.add_argument("images", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--compare-solvers", action="store_true", help="Include L-BFGS and weighted voting")
    parser.add_argument("--research", action="store_true", help="Train the six workbook ANN feature configurations")
    parser.add_argument("--max-epochs", type=positive_int, default=500)
    parser.add_argument("--patience", type=positive_int, default=30)
    args = parser.parse_args()
    if args.research:
        args.compare_solvers = True
    if args.output is None:
        args.output = (BASE / "experiments" / "color_research" if args.research else
                       BASE / "experiments" / ("color_comparison" if args.compare_solvers else "color_adam"))
    with threadpool_limits(limits=1):
        train(args)


if __name__ == "__main__":
    main()
