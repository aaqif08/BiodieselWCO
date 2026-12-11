"""Load models and validate user-supplied feature values."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from advanced_models import CheckpointUnavailable, LimiXRegressor, TabMRegressor
from data_utils import dataset_version
from limix_runtime import CHECKPOINT_SHA256 as OFFICIAL_CHECKPOINT_SHA256
from model_core import MeanRegressor, PreparedRegressor

ROOT = Path(__file__).resolve().parent
DEFAULT_CHECKPOINT = ROOT / "checkpoints" / "LimiX-2M.ckpt"
MODELS = ["Mean_Baseline", "Elastic_Net", "Random_Forest", "TabM", "LimiX"]


def read_registry(directory):
    path = Path(directory) / "registry.json"
    return json.loads(path.read_text(encoding="utf8")) if path.is_file() else {"artifacts": []}


def artifact_path(directory, relative):
    root = Path(directory).resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Artifact path escapes the selected results directory")
    return path


def load_model(directory, metadata, checkpoint=None):
    """Use locally generated artifacts or artifacts from a trusted run."""
    path = artifact_path(directory, metadata["artifact"])
    format_name = metadata["format"]
    if format_name == "mean-json":
        return MeanRegressor(json.loads(path.read_text(encoding="utf8"))["mean"])
    if format_name == "joblib":
        return joblib.load(path)
    if format_name == "pytorch":
        model = TabMRegressor.load(path)
    elif format_name == "limix-context":
        required = metadata["limix_checkpoint"]
        checkpoint = Path(checkpoint) if checkpoint else DEFAULT_CHECKPOINT.with_name(required["name"])
        if not checkpoint.is_file() or dataset_version(checkpoint) != required["sha256"]:
            raise CheckpointUnavailable(f"Provide trusted {required['name']} with SHA-256 {required['sha256']}")
        import torch

        torch.set_num_threads(1)
        model = LimiXRegressor.load(path, checkpoint, metadata["limix_config"], metadata["seed"])
    else:
        raise ValueError(f"Unsupported artifact format {format_name}")
    pre = joblib.load(artifact_path(directory, metadata["preprocessor_artifact"]))
    return PreparedRegressor(pre, model)


def feature_frame(metadata, rows):
    fields = [feature["column"] for feature in metadata["features"]]
    return pd.DataFrame(rows, columns=fields).replace({None: np.nan})


def predict_inputs(model, metadata, inputs):
    schema = metadata["features"]
    unknown = set(inputs) - {f["column"] for f in schema}
    if unknown:
        raise ValueError(f"Unknown fields: {', '.join(sorted(unknown))}")
    values, warnings, missing = {}, [], []
    for f in schema:
        column, value = f["column"], inputs.get(f["column"])
        if value is None or value == "":
            missing.append(f["name"])
            continue
        if f["type"] == "category":
            if not isinstance(value, str):
                raise ValueError(f"{f['name']} must be text")
            value = value.strip().upper()
            if value not in f["values"]:
                warnings.append(f"Feedstock {value!r} was absent from training")
            elif f["category_counts"][value] < 5:
                warnings.append(f"Feedstock {value!r} has fewer than five training records")
        else:
            try:
                if isinstance(value, bool):
                    raise ValueError
                value = float(value)
            except (TypeError, ValueError, OverflowError):
                raise ValueError(f"{f['name']} must be a finite number") from None
            if not np.isfinite(value):
                raise ValueError(f"{f['name']} must be a finite number")
            if f["range"] is None:
                warnings.append(f"{f['name']} has no observed training values")
            elif not f["range"][0] <= value <= f["range"][1]:
                warnings.append(f"{f['name']} is outside the observed training range {f['range']}")
        values[column] = value
    if not values:
        raise ValueError("Enter at least one feature")
    if missing and metadata["model"] != "Mean_Baseline":
        warnings.append("Training preprocessing fills omitted inputs: " + ", ".join(missing))
    result = float(model.predict(feature_frame(metadata, [values]))[0])
    if not np.isfinite(result):
        raise ValueError("The model returned a non-finite prediction")
    return dict(prediction=result, unit=metadata["target_unit"], target=metadata["target"],
                model=metadata["model"], warnings=warnings, limitations=metadata["limitations"])
