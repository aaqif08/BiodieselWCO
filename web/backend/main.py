"""Biodiesel Intelligence API and production frontend entry point."""
from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import tempfile
import uuid
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from threading import Lock
from zipfile import ZIP_DEFLATED, ZipFile

import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from data_utils import FILLED, INPUTS, KEY, LIMITATION, NAMES, TARGETS, UNITS
from data_utils import dataset_report, dataset_version, eligible, load_book, measurements
from model_registry import MODELS, ROOT, load_model, predict_inputs, read_registry
from visualizations import DATA_PLOTS, EVAL_PLOTS, RESPONSE_PLOTS, TITLES
from visualizations import data_plot, evaluation_plot, read_results, response_plot

MAX_BYTES = 15 * 1024 * 1024


@dataclass
class Dataset:
    name: str
    content: bytes
    filled: pd.DataFrame
    raw: pd.DataFrame
    observed: pd.DataFrame
    report: dict

    @classmethod
    def from_bytes(cls, name, content):
        filled, raw = load_book(content)
        return cls(name, content, filled, raw, measurements(filled, raw),
                   dataset_report(filled, raw, dataset_version(content)))


class PredictRequest(BaseModel):
    target: str
    model: str
    run: str = "default"
    inputs: dict[str, str | float | int | None]


class TrainRequest(BaseModel):
    targets: list[str] = Field(min_length=1, max_length=len(TARGETS))
    models: list[str] = Field(min_length=1, max_length=len(MODELS))
    folds: int = Field(default=5, ge=2, le=10)
    tabm_epochs: int = Field(default=120, ge=1, le=500)
    seed: int = Field(default=42, ge=0, le=2**32 - 1)


def records(frame):
    return json.loads(frame.to_json(orient="records"))


def file_response(content, filename, media_type):
    return Response(content, media_type=media_type,
                    headers={"Content-Disposition": f'attachment; filename="{filename}"'})


def create_app(workbook=None, results=None, serve_frontend=True):
    api = FastAPI(title="Biodiesel Intelligence API")
    workbook = Path(workbook or os.environ.get("BIODIESEL_WORKBOOK", ROOT / "WCO_FINAL_dataset.xlsx"))
    result_root = Path(results or os.environ.get("BIODIESEL_RESULTS", ROOT / "results")).resolve()
    checkpoint = os.environ.get("BIODIESEL_LIMIX_CHECKPOINT")
    active = Dataset.from_bytes(workbook.name, workbook.read_bytes())
    jobs = {}
    queue_lock, prediction_lock = Lock(), Lock()

    def resolve_run(run):
        if run == "default":
            return result_root
        try:
            if uuid.UUID(run).hex == run:
                folder = result_root / "web-runs" / run
                if folder.is_dir():
                    return folder
        except ValueError:
            pass
        raise HTTPException(404, "Training run not found")

    def matched(directory, dataset):
        registry = read_registry(directory)
        return registry.get("dataset_sha256") == dataset.report["dataset_sha256"]

    def compatible_run(run, dataset):
        directory = resolve_run(run)
        if not matched(directory, dataset):
            raise HTTPException(409, "No registered evaluation for this workbook in the selected run")
        return directory

    def artifact(directory, target, model):
        return next((entry for entry in read_registry(directory)["artifacts"]
                     if entry["target"] == target and entry["model"] == model), None)

    @lru_cache(maxsize=24)
    def cached_model(directory, target, name, timestamp):
        info = artifact(directory, target, name)
        return load_model(directory, info, checkpoint)

    @api.get("/api/health")
    def health():
        return {"ok": True, "data_loaded": True}

    @api.get("/api/summary")
    def summary():
        return dict(active.report, filename=active.name, primary_sheet=FILLED,
                    targets=[dict(column=t, name=NAMES[t], unit=UNITS[t]) for t in TARGETS],
                    limitations=LIMITATION)

    @api.post("/api/upload")
    async def upload(file: UploadFile = File(...)):
        nonlocal active
        name = Path(file.filename or "").name
        if Path(name).suffix.lower() != ".xlsx":
            raise HTTPException(400, "Upload an XLSX workbook with both expected sheets")
        content = await file.read(MAX_BYTES + 1)
        if len(content) > MAX_BYTES:
            raise HTTPException(413, "Maximum upload size is 15 MB")
        try:
            active = Dataset.from_bytes(name, content)
        except Exception as exc:
            raise HTTPException(400, f"Cannot validate workbook: {exc}") from None
        return summary()

    @api.get("/api/records")
    def dataset_records(feedstock: str = "", target: str = "", measured_only: bool = False,
                        view: str = "reported", download: bool = False):
        dataset = active
        if view not in {"reported", "filled"} or target and target not in TARGETS:
            raise HTTPException(422, "Choose a supported dataset view and target")
        frame = dataset.observed if view == "reported" else dataset.filled
        if feedstock:
            frame = frame.loc[frame.oil_type.eq(feedstock)]
        if measured_only and target:
            frame = frame.loc[dataset.observed.loc[frame.index, target].notna()]
        frame = frame.copy()
        if target:
            frame["target_provenance"] = "Missing"
            frame.loc[dataset.filled.loc[frame.index, target].notna(), "target_provenance"] = "Workbook-filled"
            frame.loc[dataset.observed.loc[frame.index, target].notna(), "target_provenance"] = "Reported"
        if download:
            return file_response(frame.to_csv(index=False), "biodiesel_records.csv", "text/csv")
        return dict(columns=frame.columns.tolist(), rows=records(frame))

    @api.get("/api/oils")
    def oils(a: str, b: str):
        frame = active.observed
        output = []
        for name in [a, b]:
            selected = frame.loc[frame.oil_type.eq(name), INPUTS[1:] + TARGETS]
            for column in selected:
                values = selected[column].dropna()
                output.append(dict(feedstock=name, column=column, name=NAMES[column], unit=UNITS[column],
                                   n=len(values), median=float(values.median()) if len(values) else None,
                                   mean=float(values.mean()) if len(values) else None))
        return output

    @api.get("/api/runs")
    def runs():
        dataset = active
        available = []
        if matched(result_root, dataset):
            available.append({"id": "default", "name": "Primary results"})
        for path in sorted((result_root / "web-runs").glob("*/registry.json"),
                           key=lambda item: item.stat().st_mtime, reverse=True):
            if matched(path.parent, dataset):
                available.append({"id": path.parent.name, "name": f"Dashboard run {path.parent.name[:8]}"})
        return available

    @api.get("/api/models")
    def models(run: str = "default"):
        dataset = active
        directory = resolve_run(run)
        if not matched(directory, dataset):
            return {"models": [{"target": t, "model": m, "status": "NOT_TRAINED"}
                               for t in TARGETS for m in MODELS], "artifacts": [], "metrics": []}
        registry = read_registry(directory)
        public_fields = ("target", "model", "model_version", "trained_at", "target_unit",
                         "features", "evaluation", "limitations")
        metadata = [{key: a[key] for key in public_fields} for a in registry["artifacts"]]
        status = json.loads((directory / "status.json").read_text(encoding="utf8"))
        states = {(r["target"], r["model"]): r for r in status}
        return {"models": [states.get((t, m), {"target": t, "model": m, "status": "NOT_TRAINED"})
                           for t in TARGETS for m in MODELS],
                "artifacts": metadata, "metrics": [a["evaluation"] for a in metadata]}

    @api.post("/api/train", status_code=202)
    def train(req: TrainRequest):
        if set(req.targets) - set(TARGETS) or set(req.models) - set(MODELS):
            raise HTTPException(422, "Unknown model or target")
        dataset = active
        with queue_lock:
            if any(p.poll() is None for p in jobs.values()):
                raise HTTPException(409, "A training run is already in progress")
            run = uuid.uuid4().hex
            directory = result_root / "web-runs" / run
            directory.mkdir(parents=True)
            snapshot = directory / "input.xlsx"
            snapshot.write_bytes(dataset.content)
            command = [
                sys.executable, str(ROOT / "train_all.py"),
                "--file", str(snapshot), "--output", str(directory),
                "--export-plots", "--folds", str(req.folds), "--tabm-epochs", str(req.tabm_epochs), "--seed", str(req.seed),
                "--targets", *dict.fromkeys(req.targets), "--models", *dict.fromkeys(req.models),
            ]
            if checkpoint:
                command.extend(["--limix-checkpoint", checkpoint])
            # Keep training outside the API worker and use the same interpreter as the server.
            with (directory / "training.log").open("wb") as log:
                jobs[run] = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        return {"run": run}

    @api.get("/api/train/{run}")
    def training_state(run: str):
        directory = resolve_run(run)
        worker = jobs.get(run)
        if worker is not None and worker.poll() is None:
            return {"state": "RUNNING"}
        if (directory / "registry.json").exists():
            return {"state": "COMPLETED", "models": models(run)["models"]}
        log_path = directory / "training.log"
        log = log_path.read_text(encoding="utf8", errors="replace")[-3500:] if log_path.is_file() else ""
        return {"state": "FAILED", "log": log}

    @api.post("/api/predict")
    def predict(req: PredictRequest):
        directory = compatible_run(req.run, active)
        info = artifact(directory, req.target, req.model)
        if info is None:
            raise HTTPException(409, "The requested model has no evaluated artifact for this target")
        try:
            with prediction_lock:
                model = cached_model(directory, req.target, req.model, info["trained_at"])
                return predict_inputs(model, info, req.inputs)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None
        except (ImportError, RuntimeError, OSError) as exc:
            raise HTTPException(503, f"Cannot run this artifact: {exc}") from None

    @api.get("/api/chart")
    def chart(kind: str, target: str, model: str = "TabM", run: str = "default", feedstock: str = "",
              x: str = "T", y: str = "t", fields: str = "", format: str = "json"):
        dataset = active
        if target not in TARGETS or kind not in TITLES or format not in {"json", "html", "png", "svg"}:
            raise HTTPException(422, "Unknown target, chart type, or export format")
        try:
            if kind in DATA_PLOTS:
                frame = dataset.observed
                if feedstock:
                    frame = frame.loc[frame.oil_type.eq(feedstock)]
                fig = data_plot(kind, frame, target, fields.split(",") if fields else None)
            else:
                directory = compatible_run(run, dataset)
                if kind in EVAL_PLOTS:
                    fig = evaluation_plot(kind, target, model, *read_results(directory))
                elif kind in RESPONSE_PLOTS:
                    info = artifact(directory, target, model)
                    if not info:
                        raise ValueError("This response plot requires a fitted model with held-out predictions")
                    with prediction_lock:
                        pipe = cached_model(directory, target, model, info["trained_at"])
                        fig = response_plot(kind, eligible(dataset.filled, dataset.raw, target),
                                            target, pipe, info, x, y)
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from None
        except (ImportError, RuntimeError, OSError) as exc:
            raise HTTPException(503, f"Chart unavailable: {exc}") from None
        if format == "json":
            return Response(fig.to_json(), media_type="application/json")
        name = f"biodiesel_{target}_{kind}.{format}"
        if format == "html":
            return file_response(fig.to_html(include_plotlyjs=True), name, "text/html")
        try:
            mime = "image/png" if format == "png" else "image/svg+xml"
            return file_response(fig.to_image(format=format, width=950, height=680), name, mime)
        except Exception as exc:
            raise HTTPException(503, f"Static export requires a working Kaleido and Chrome: {exc}") from None

    @api.get("/api/reports/{name}")
    def report(name: str, run: str = "default"):
        dataset = active
        if name == "dataset_report.json":
            return file_response(json.dumps(dataset.report, indent=2), name, "application/json")
        allowed = {"metrics.csv", "out_of_fold_predictions.csv", "feature_importance.csv", "status.json", "registry.json"}
        if name not in allowed and name != "research_report.zip":
            raise HTTPException(404, "Unknown report")
        directory = compatible_run(run, dataset)
        if name in allowed:
            return FileResponse(directory / name, filename=name)
        bundle = tempfile.SpooledTemporaryFile(max_size=8 * 1024 * 1024)
        with ZipFile(bundle, "w", ZIP_DEFLATED) as archive:
            archive.writestr("reported_records.csv", dataset.observed.to_csv(index=False))
            archive.writestr("dataset_report.json", json.dumps(dataset.report, indent=2))
            for item in sorted(allowed):
                if (directory / item).is_file():
                    archive.write(directory / item, item)
            for plot in (directory / "plots").rglob("*"):
                if plot.is_file():
                    archive.write(plot, plot.relative_to(directory))

        def chunks():
            with bundle:
                bundle.seek(0)
                while data := bundle.read(65536):
                    yield data

        return StreamingResponse(chunks(), media_type="application/zip",
                                 headers={"Content-Disposition": f'attachment; filename="{name}"'})

    dist = ROOT / "web" / "frontend" / "dist"
    if serve_frontend and (dist / "index.html").is_file():
        api.mount("/", StaticFiles(directory=dist, html=True), name="dashboard")
    return api


app = create_app()
