"""Train fuel-property models and evaluate held-out publication groups."""
import argparse
import json
import platform
import time
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from advanced_models import CheckpointUnavailable, LimiXRegressor, TabMRegressor
from data_utils import INPUTS, KEY, LIMITATION, NAMES, TARGETS, UNITS, dataset_report, dataset_version, eligible, load_book
from model_core import FeaturePreprocessor, MeanRegressor, PreparedRegressor, group_folds
from model_registry import DEFAULT_CHECKPOINT, MODELS, OFFICIAL_CHECKPOINT_SHA256

SEED = 42
MODEL_VERSION = "2.0.0"
MIN_RECORDS = 12
MIN_PUBLICATIONS = 5
METRIC_FIELDS = ["target", "model", "r2", "rmse", "mae", "mape_pct", "fit_seconds",
                 "predict_seconds", "refit_seconds", "n_records", "n_publications", "folds"]
OOF_FIELDS = ["target", "model", KEY, "source_id", "src_inferred", "oil_type",
              "fold", "observed", "predicted", "error"]
IMPORTANCE_FIELDS = ["target", "model", "feature", "importance", "method"]


def versions():
    packages = {"python": platform.python_version(), "platform": platform.platform()}
    for name in ("numpy", "scipy", "pandas", "scikit-learn", "joblib", "openpyxl", "torch", "tabm", "ldm-limix"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            pass
    return packages


def write_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def sklearn_preprocessor(scale=True):
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    numerical = SimpleImputer(strategy="median", keep_empty_features=True)
    if scale:
        numerical = Pipeline([("impute", numerical), ("scale", StandardScaler())])
    category = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="(missing)")),
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([("num", numerical, INPUTS[1:]), ("cat", category, ["oil_type"])])


def fit_model(name, X, y, groups, args):
    if name == "Mean_Baseline":
        return MeanRegressor(float(y.mean())), {"strategy": "mean"}
    if name == "Elastic_Net":
        from sklearn.compose import TransformedTargetRegressor
        from sklearn.linear_model import ElasticNet
        from sklearn.model_selection import GridSearchCV, GroupKFold
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler

        regression = TransformedTargetRegressor(
            regressor=ElasticNet(max_iter=20000, random_state=args.seed), transformer=StandardScaler(),
        )
        pipeline = Pipeline([("pre", sklearn_preprocessor()), ("model", regression)])
        search = GridSearchCV(
            pipeline, {"model__regressor__alpha": [0.003, 0.03, 0.1, 0.3, 1.0],
                       "model__regressor__l1_ratio": [0.1, 0.5, 0.9]},
            cv=GroupKFold(min(4, groups.nunique())), scoring="neg_mean_absolute_error",
            error_score="raise",
        )
        search.fit(X, y, groups=groups)
        return search.best_estimator_, {k.rsplit("__", 1)[-1]: v for k, v in search.best_params_.items()}
    if name == "Random_Forest":
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.pipeline import Pipeline

        settings = dict(n_estimators=250, min_samples_leaf=2, max_features=0.75, random_state=args.seed, n_jobs=1)
        model = Pipeline([("pre", sklearn_preprocessor(False)), ("model", RandomForestRegressor(**settings))])
        return model.fit(X, y), settings

    if name == "LimiX":
        if not args.limix_checkpoint.is_file():
            raise CheckpointUnavailable(f"Set --limix-checkpoint to a released checkpoint. Missing {args.limix_checkpoint}")
        if args.limix_config and not args.limix_config.is_file():
            raise CheckpointUnavailable(f"LimiX config is missing at {args.limix_config}")
        config = json.loads(args.limix_config.read_text(encoding="utf8")) if args.limix_config else None
        import torch

        torch.set_num_threads(1)
        pre = FeaturePreprocessor(scale=False)
        model = LimiXRegressor(args.limix_checkpoint, config, args.seed, args.limix_device)
        model.fit(pre.fit_transform(X), y)
        settings = dict(device=args.limix_device, method="in-context regression")
    else:
        import torch

        torch.set_num_threads(1)
        inner_train, inner_val = next(group_folds(groups, min(5, groups.nunique())))
        inner_pre = FeaturePreprocessor(scale=True).fit(X.iloc[inner_train])
        selector = TabMRegressor(epochs=args.tabm_epochs, seed=args.seed)
        selector.fit(inner_pre.transform(X.iloc[inner_train]), y[inner_train], validation=(
            inner_pre.transform(X.iloc[inner_val]), y[inner_val],
        ))
        pre = FeaturePreprocessor(scale=True)
        model = TabMRegressor(epochs=selector.best_epoch, seed=args.seed)
        model.fit(pre.fit_transform(X), y)
        settings = dict(model.settings, maximum_epochs=args.tabm_epochs)
    return PreparedRegressor(pre, model), settings


def evaluation_metrics(observed, predicted, target):
    error = predicted - observed
    total = float(np.sum(np.square(observed - observed.mean())))
    r2 = float(1 - np.sum(np.square(error)) / total) if total > 0 else None
    # Celsius has an arbitrary zero even when every observation is positive.
    mape = (float(100 * np.mean(np.abs((predicted - observed) / observed)))
            if target not in {"Flash", "Cloud", "Pour"} and np.all(observed > 0) else None)
    return dict(r2=r2, rmse=float(np.sqrt(np.mean(np.square(error)))),
                mae=float(np.mean(np.abs(error))), mape_pct=mape)


def feature_schema(frame):
    result = []
    for name in INPUTS:
        values = frame[name].dropna()
        field = dict(column=name, name=NAMES[name], unit=UNITS[name], observed=len(values))
        if name == "oil_type":
            counts = {str(k): int(v) for k, v in values.value_counts().items()}
            field.update(type="category", values=sorted(counts), category_counts=counts)
        else:
            bounds = [float(values.min()), float(values.max())] if len(values) else None
            field.update(type="number", range=bounds, median=float(values.median()) if bounds else None)
        result.append(field)
    return result


def save_artifact(directory, pipeline, metadata):
    name = metadata["model"]
    stem = f"artifacts/{metadata['target']}_{name}"
    (directory / "artifacts").mkdir(exist_ok=True)
    if name in {"TabM", "LimiX"}:
        estimator = pipeline.estimator
        metadata["preprocessor_artifact"] = f"{stem}.pre.joblib"
        joblib.dump(pipeline.pre, directory / metadata["preprocessor_artifact"])
        suffix, format_name = (".pt", "pytorch") if name == "TabM" else (".npz", "limix-context")
        metadata.update(artifact=stem + suffix, format=format_name)
        if name == "LimiX":
            metadata["limix_config"] = estimator.config
            metadata["limix_checkpoint"] = dict(name=estimator.checkpoint.name,
                                                  sha256=dataset_version(estimator.checkpoint))
            if metadata["limix_checkpoint"]["sha256"] == OFFICIAL_CHECKPOINT_SHA256:
                from limix_runtime import REVISION

                metadata["limix_source_revision"] = REVISION
        estimator.save(directory / metadata["artifact"])
    elif name == "Mean_Baseline":
        metadata.update(artifact=stem + ".mean.json", format="mean-json")
        write_json(directory / metadata["artifact"], {"mean": pipeline.value})
    else:
        metadata.update(artifact=stem + ".joblib", format="joblib")
        joblib.dump(pipeline, directory / metadata["artifact"])
    write_json(directory / (stem + ".json"), metadata)


def importance_rows(pipeline, target, name):
    if name not in {"Elastic_Net", "Random_Forest"}:
        return []
    estimator = pipeline.named_steps["model"]
    if name == "Elastic_Net":
        scores, method = np.abs(estimator.regressor_.coef_), "Absolute standardized-target coefficient"
    else:
        scores, method = estimator.feature_importances_, "Impurity decrease"
    fields = pipeline.named_steps["pre"].get_feature_names_out()
    return [dict(target=target, model=name, feature=f, importance=float(v), method=method)
            for f, v in zip(fields, scores)]


def train_run(args):
    out = Path(args.output)
    file = Path(args.file)
    filled, raw = load_book(file)
    digest = dataset_version(file)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "dataset_report.json", dataset_report(filled, raw, digest))
    environment = versions()
    manifest = dict(model_version=MODEL_VERSION, dataset_sha256=digest, packages=environment,
                    seed=args.seed, validation="Balanced publication-held-out folds by source_id; row-weighted pooled OOF",
                    requested_folds=args.folds, requested_targets=args.targets, requested_models=args.models,
                    maximum_tabm_epochs=args.tabm_epochs, artifacts=[])
    metrics, predictions, status, importances = [], [], [], []
    if args.validate_only:
        return status

    for target in args.targets:
        data = eligible(filled, raw, target)
        X, y, groups = data[INPUTS], data[target].to_numpy(float), data.source_id
        n_groups = groups.nunique()
        for name in args.models:
            entry = dict(target=target, model=name)
            if len(data) < MIN_RECORDS or n_groups < MIN_PUBLICATIONS:
                status.append(dict(entry, status="INSUFFICIENT_MEASURED_DATA",
                                   reason=f"{len(data)} eligible records and {n_groups} publication groups; "
                                          f"requires {MIN_RECORDS} records and {MIN_PUBLICATIONS} groups."))
                continue
            try:
                if name == "LimiX" and args.limix_checkpoint.resolve() == DEFAULT_CHECKPOINT.resolve() and (
                    args.limix_checkpoint.exists()
                    and dataset_version(args.limix_checkpoint) != OFFICIAL_CHECKPOINT_SHA256
                ):
                    raise CheckpointUnavailable("Default LimiX-2M checkpoint differs from its published SHA-256")
                n_folds = min(args.folds, n_groups)
                estimates, assignment = np.full(len(y), np.nan), np.zeros(len(y), dtype=int)
                fit_seconds = predict_seconds = 0.0
                fold_settings = []
                for fold, (train, test) in enumerate(group_folds(groups, n_folds), 1):
                    started = time.perf_counter()
                    fitted, parameters = fit_model(name, X.iloc[train], y[train], groups.iloc[train], args)
                    fit_seconds += time.perf_counter() - started
                    started = time.perf_counter()
                    estimates[test] = np.asarray(fitted.predict(X.iloc[test])).reshape(-1)
                    predict_seconds += time.perf_counter() - started
                    assignment[test] = fold
                    fold_settings.append(dict(fold=fold, settings=parameters))
                if not np.isfinite(estimates).all() or not assignment.all():
                    raise ValueError("Missing or non-finite held-out predictions")
                started = time.perf_counter()
                final, settings = fit_model(name, X, y, groups, args)
                refit_seconds = time.perf_counter() - started
                metric = dict(entry, **evaluation_metrics(y, estimates, target),
                              fit_seconds=fit_seconds, predict_seconds=predict_seconds, refit_seconds=refit_seconds,
                              n_records=len(data), n_publications=int(n_groups), folds=n_folds)
                metadata = dict(entry, model_version=MODEL_VERSION, target_unit=UNITS[target],
                                features=feature_schema(X), evaluation=metric, seed=args.seed,
                                trained_at=datetime.now(timezone.utc).isoformat(), packages=environment,
                                dataset_sha256=digest, settings=settings, fold_settings=fold_settings,
                                preprocessing=("Uses only the mean target value." if name == "Mean_Baseline" else
                                               "Fold-fitted median imputation and one-hot encoding; "
                                               "numeric scaling for Elastic Net and TabM."),
                                limitations=LIMITATION)
                save_artifact(out, final, metadata)
                manifest["artifacts"].append(metadata)
                metrics.append(metric)
                oof = data[[KEY, "source_id", "src_inferred", "oil_type"]].assign(
                    **entry, fold=assignment, observed=y, predicted=estimates, error=estimates - y,
                )
                predictions.extend(oof.to_dict("records"))
                importances.extend(importance_rows(final, target, name))
                status.append(dict(entry, status="TRAINED", artifact=metadata["artifact"]))
                print(f"OK {target} {name} RMSE={metric['rmse']:.4g}", flush=True)
            except Exception as exc:
                reason = f"{type(exc).__name__}: {exc}"
                if isinstance(exc, CheckpointUnavailable):
                    state = "CHECKPOINT_UNAVAILABLE"
                elif "Application Control" in reason or "WinError 4551" in reason:
                    state = "OS_POLICY_BLOCKED"
                elif isinstance(exc, ImportError):
                    state = "DEPENDENCY_UNAVAILABLE"
                else:
                    state = "FAILED"
                status.append(dict(entry, status=state, reason=reason))
                print(f"{state} {target} {name} {reason}", flush=True)

    pd.DataFrame(metrics, columns=METRIC_FIELDS).to_csv(out / "metrics.csv", index=False)
    pd.DataFrame(predictions, columns=OOF_FIELDS).to_csv(out / "out_of_fold_predictions.csv", index=False)
    pd.DataFrame(importances, columns=IMPORTANCE_FIELDS).to_csv(out / "feature_importance.csv", index=False)
    write_json(out / "status.json", status)
    write_json(out / "registry.json", manifest)
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", default="WCO_FINAL_dataset.xlsx")
    parser.add_argument("--targets", nargs="+", choices=TARGETS, default=TARGETS)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--limix-checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--limix-config", type=Path)
    parser.add_argument("--limix-device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--output", default="results")
    parser.add_argument("--tabm-epochs", type=int, default=120)
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--export-plots", action="store_true", help="Export HTML plots for trained targets")
    args = parser.parse_args()
    if args.folds < 2 or args.tabm_epochs < 1 or args.seed < 0:
        parser.error("Folds must be at least 2; epochs at least 1; seed nonnegative.")
    status = train_run(args)
    if args.export_plots and not args.validate_only:
        from visualizations import export_charts

        for target in args.targets:
            export_charts(args.file, args.output, target, formats=("html",))
    return status


if __name__ == "__main__":
    main()
