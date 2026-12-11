"""Integration tests for the workbook, evaluation, saved models, and dashboard API."""
import io
import json
import tempfile
import time
import unittest
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from data_utils import FILLED, INPUTS, KEY, RAW, TARGETS, dataset_report, dataset_version, eligible, load_book, measurements
from model_core import FeaturePreprocessor, group_folds
from model_registry import ROOT, artifact_path, load_model, predict_inputs, read_registry
from train_all import evaluation_metrics
from web.backend.main import create_app

WORKBOOK = ROOT / "WCO_FINAL_dataset.xlsx"
RESULTS = ROOT / "results"


class DatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.filled, cls.raw = load_book(WORKBOOK)

    def test_primary_sheet_and_provenance(self):
        report = dataset_report(self.filled, self.raw, dataset_version(WORKBOOK))
        self.assertEqual((report["primary_sheet"], report["provenance_sheet"]), (FILLED, RAW))
        self.assertEqual(report["records"], len(self.filled))
        frame = measurements(self.filled, self.raw)
        for target in TARGETS:
            masked = self.raw[target].isna() & self.filled[target].notna()
            self.assertTrue(masked.any())
            self.assertTrue(frame.loc[masked, target].isna().all())
            data = eligible(self.filled, self.raw, target)
            self.assertNotIn("[UNK]", data.source_id.tolist())
            reported = self.raw.set_index(KEY).loc[data[KEY], target].to_numpy()
            np.testing.assert_allclose(reported, data[target])

    def test_held_out_publications_and_preprocessing(self):
        data = eligible(self.filled, self.raw, "BD_Visc")
        assigned = Counter()
        for train, test in group_folds(data.source_id, 5):
            self.assertTrue(set(data.source_id.iloc[train]).isdisjoint(data.source_id.iloc[test]))
            assigned.update(test.tolist())
            x_train, x_test = data.iloc[train][INPUTS], data.iloc[test][INPUTS].copy()
            x_test["oil_type"] = "UNSEEN"
            processor = FeaturePreprocessor(scale=True).fit(x_train)
            self.assertNotIn("UNSEEN", processor.categories)
            pd.testing.assert_series_equal(processor.medians, x_train[INPUTS[1:]].median().fillna(0))
            self.assertTrue(np.isfinite(processor.transform(x_test)).all())
        self.assertEqual(set(assigned.values()), {1})
        self.assertEqual(len(assigned), len(data))

    def test_metrics_and_undefined_mape(self):
        observed = np.array([1.0, 2.0, 3.0])
        predicted = np.array([1.0, 1.0, 4.0])
        scores = evaluation_metrics(observed, predicted, "CV")
        self.assertAlmostEqual(scores["mae"], 2 / 3)
        self.assertAlmostEqual(scores["rmse"], np.sqrt(2 / 3))
        self.assertAlmostEqual(scores["r2"], 0)
        self.assertAlmostEqual(scores["mape_pct"], 100 * (0.5 + 1 / 3) / 3)
        self.assertIsNone(evaluation_metrics(observed, predicted, "Flash")["mape_pct"])
        self.assertIsNone(evaluation_metrics(observed - 1, predicted, "CV")["mape_pct"])


class IntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(create_app(WORKBOOK, RESULTS, serve_frontend=False))
        cls.registry = read_registry(RESULTS)

    def test_artifact_roundtrip_and_oof(self):
        frame = pd.read_csv(RESULTS / "out_of_fold_predictions.csv")
        self.assertGreater(len(self.registry["artifacts"]), 0)
        for metadata in self.registry["artifacts"]:
            name, target = metadata["model"], metadata["target"]
            with self.subTest(name=name, target=target):
                selection = frame.loc[frame.model.eq(name) & frame.target.eq(target)]
                self.assertFalse(selection.duplicated(KEY).any())
                self.assertTrue(selection.groupby("source_id").fold.nunique().eq(1).all())
                self.assertEqual(len(selection), metadata["evaluation"]["n_records"])
                self.assertEqual(selection.source_id.nunique(), metadata["evaluation"]["n_publications"])
                scores = evaluation_metrics(selection.observed.to_numpy(), selection.predicted.to_numpy(), target)
                self.assertAlmostEqual(scores["rmse"], metadata["evaluation"]["rmse"])
                model = load_model(RESULTS, metadata)
                features = {"oil_type": "WCO", "T": 65}
                prediction = predict_inputs(model, metadata, features)
                self.assertTrue(np.isfinite(prediction["prediction"]))
                if name == "Mean_Baseline":
                    path = artifact_path(RESULTS, metadata["artifact"])
                    self.assertEqual(prediction["prediction"], json.loads(path.read_text())["mean"])

    def test_prediction_api_and_dataset_filters(self):
        self.assertEqual(self.client.get("/api/health").status_code, 200)
        summary = self.client.get("/api/summary").json()
        self.assertEqual(summary["primary_sheet"], FILLED)
        report = self.client.get("/api/models").json()
        self.assertEqual(len(report["models"]), 30)
        data = self.client.get("/api/records", params={
            "feedstock": "WCO", "target": "Cloud", "measured_only": True, "view": "filled",
        }).json()
        self.assertTrue(data["rows"])
        self.assertTrue(all(r["oil_type"] == "WCO" and r["target_provenance"] == "Reported" for r in data["rows"]))
        payload = {"target": "BD_Visc", "model": "TabM", "inputs": {"oil_type": "UNSEEN", "T": 1000}}
        response = self.client.post("/api/predict", json=payload)
        self.assertEqual(response.status_code, 200, response.text)
        warnings = " ".join(response.json()["warnings"])
        self.assertIn("absent from training", warnings)
        self.assertIn("outside the observed training range", warnings)
        payload["inputs"] = {"T": "nan"}
        self.assertEqual(self.client.post("/api/predict", json=payload).status_code, 422)

    def test_scientific_charts_and_reports(self):
        for kind in ["raincloud", "ridgeline", "parallel", "taylor", "radar", "surface",
                     "contour", "bland", "predicted", "residual", "publication"]:
            with self.subTest(kind=kind):
                response = self.client.get("/api/chart", params={"target": "BD_Visc", "kind": kind})
                self.assertEqual(response.status_code, 200, response.text[:400])
                self.assertTrue(response.json()["data"])
        for fmt, prefix in [("html", b"<!doctype html>"), ("png", b"\x89PNG"), ("svg", b"<svg")]:
            response = self.client.get("/api/chart", params={"target": "BD_Visc", "kind": "raincloud", "format": fmt})
            self.assertEqual(response.status_code, 200, response.text[:400])
            self.assertTrue(response.content.lower().startswith(prefix.lower()), (fmt, response.content[:100]))
        bundle = self.client.get("/api/reports/research_report.zip")
        self.assertEqual(bundle.status_code, 200)
        with ZipFile(io.BytesIO(bundle.content)) as archive:
            self.assertIn("metrics.csv", archive.namelist())
            self.assertIn("dataset_report.json", archive.namelist())
            self.assertIn("plots/BD_Visc/raincloud.html", archive.namelist())

    def test_dashboard_training_job(self):
        (ROOT / ".verification").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT / ".verification") as folder:
            client = TestClient(create_app(WORKBOOK, Path(folder), serve_frontend=False))
            job = client.post("/api/train", json={"targets": ["Pour"], "models": ["Mean_Baseline"],
                                                 "folds": 3, "tabm_epochs": 1})
            self.assertEqual(job.status_code, 202, job.text)
            run = job.json()["run"]
            for _ in range(160):
                status = client.get(f"/api/train/{run}").json()
                if status["state"] != "RUNNING":
                    break
                time.sleep(0.2)
            self.assertEqual(status["state"], "COMPLETED", status)
            models = client.get("/api/models", params={"run": run}).json()
            self.assertEqual(len(models["artifacts"]), 1)
            self.assertEqual(models["artifacts"][0]["target"], "Pour")


if __name__ == "__main__":
    (ROOT / ".verification").mkdir(exist_ok=True)
    unittest.main()
