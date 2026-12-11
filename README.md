# Biodiesel Intelligence

Train and compare fuel-property models on the supplied workbook. The React application and FastAPI backend from the Biodiesel Intelligence starter are integrated under `web/`.

## Start on Windows

From the directory containing this README, start the built dashboard.

```powershell
.\.venv\Scripts\python.exe -m uvicorn web.backend.main:app --host 127.0.0.1 --port 8000
```

Open [the local dashboard](http://127.0.0.1:8000). It opens the supplied workbook and this directory's `results/` automatically. It serves one local research session. The Upload workbook control accepts an XLSX file with the same two-sheet schema. Use Model Training to save a new run under `results/web-runs/` and use the results selector to switch back to the primary run.

To set up dependencies or rebuild the frontend on Windows, use:

```powershell
.\setup_windows.ps1 -InstallLimiX -BuildWeb
```

The script reuses `.venv` when present and creates a project-local Python 3.14 environment when needed. Use `-EnvironmentName .venv-fresh` to request a separate environment. The requirements files pin the tested direct dependency set. `-BuildWeb` uses Node.js and the starter's npm lockfile. Static plot export requires Chrome or Chromium for Kaleido. Use `npm.cmd --prefix web/frontend run dev` for hot reload with FastAPI on port 8000.

[Windows diagnosis, event IDs, exact blocked files and administrator guidance](ENVIRONMENT.md)

## Workbook and validation

`WCO_FINAL_dataset.xlsx` uses **`final_data_filled`** as the primary sheet. Both sheets have 123 records. The loader aligns `final_data_with_NA` by `excel_row_in_raw` and checks feedstock, source and inferred-source identity. The Dataset Explorer defaults to the filled sheet and marks each selected target's provenance.

For modelling and measured-data plots, the loader masks cells originally blank and restores any reported value that differs between sheets. Training uses the workbook-reported target, feedstock, feedstock density and viscosity, FFA/acid number, reaction temperature and time, methanol-to-oil ratio, and catalyst loading. Rows without a known publication identifier are excluded from evaluation. Indistinguishable inputs and target values within a publication collapse to one evaluation row. The audit records the exact counts. IDs marked as inferred in the workbook remain in their assigned group and retain that flag in held-out predictions.

| Fuel property | Workbook-reported values | Evaluation records | Publication groups |
|---|---:|---:|---:|
| Viscosity | 100 | 94 | 67 |
| Density | 100 | 94 | 68 |
| Flash point | 83 | 76 | 52 |
| Calorific value | 77 | 77 | 54 |
| Cloud point | 28 | 27 | 16 |
| Pour point | 52 | 44 | 27 |

The workbook contains nine feedstock categories and 75 known publication identifiers. Three rows have an unknown identifier and 20 have an inferred identifier. It lacks a bibliography, test-temperature data, a data dictionary, and sample-level experimental identifiers beyond its internal record keys. The UI labels likely engineering units and leaves ambiguous FFA/acid number, catalyst loading, and methanol conventions on their workbook scale. Independent confirmation of the measurements and same-experiment pairing requires the original publications.

[Machine-readable dataset audit](results/dataset_report.json)

## Training and prediction

```powershell
.\.venv\Scripts\python.exe train_all.py --validate-only
.\.venv\Scripts\python.exe train_all.py --output results-new
.\.venv\Scripts\python.exe visualizations.py --results results-new
```

The default training request attempts all five models on all six fuel properties, with five publication-held-out folds. Models require at least 12 eligible records and five known publication groups. Every tested record receives one out-of-fold prediction. R², RMSE and MAE use pooled predictions, weighted by record. MAPE is reported as a percentage for positive ratio-scale targets. The CSV also records fold fit time, prediction time, full-data refit time, and sample and publication counts.

- **Mean Baseline** uses the mean of the fitting targets, with a JSON artifact.
- **Elastic Net** uses an inner GroupKFold search for alpha and l1 ratio and refits with preprocessing inside each split. It exports a joblib pipeline and absolute coefficient magnitudes for supported runs.
- **Random Forest** uses scikit-learn's `RandomForestRegressor` with fixed, seeded settings and exports its joblib pipeline and impurity-based feature importance.
- **TabM** uses the official Yandex `TabM.make` architecture and trains each ensemble head with squared-error loss. A publication-disjoint inner split selects the epoch count. The refit uses every outer-training row for that number of epochs. PyTorch state dictionaries and preprocessing are saved separately. Inference averages the heads.
- **LimiX** uses the released LimiX-2M weights and the matching official CPU inference code. Each prediction supplies one query and a context of fitting records. The artifact stores the context arrays and checkpoint hash. Windows setup and the Colab notebook install the checksum-verified source and its no-retrieval configuration. [Official CPU runtime revision](https://github.com/limix-ldm-ai/LimiX/commit/98f5b556713cdea318e40cd37f50f002755f9283)

The default LimiX checkpoint path is `checkpoints/LimiX-2M.ckpt`. Its verified SHA-256 is `16f385d5201dc17cd6a8eb18becb0b4f8b3603838423b9f06062106acc965513`. For a different official release, supply `--limix-checkpoint` and its compatible `--limix-config`. To resolve that checkpoint from the dashboard, set `BIODIESEL_LIMIX_CHECKPOINT` to its local path. Built with StableAI LimiX. [Official distribution](https://pypi.org/project/ldm-limix/) · [LimiX-2M checkpoint and license](https://huggingface.co/stable-ai/LimiX-2M)

Prediction example:

```powershell
'{"oil_type":"WCO","T":65,"t":60}' | Set-Content -Encoding utf8 prediction-input.json
.\.venv\Scripts\python.exe predict.py --results results --model TabM --target BD_Visc --input-file prediction-input.json
```

The predictor reports missing-input handling, uncommon or unseen feedstocks, and numeric values outside marginal training ranges. Those checks cannot establish joint input support. Load only artifacts you generated or obtained from a trusted source. The registry records the package versions, seed, workbook SHA-256, model settings, feature schema, units, timestamp, and metrics. Use `BIODIESEL_RESULTS` to point the server at an imported result directory.

## Results delivered

The local Windows run evaluated all five models for all six properties using five publication-held-out folds. It saved 30 fitted artifacts and 2,060 held-out predictions. Random Forest had the lowest RMSE for viscosity and cloud point, Elastic Net for calorific value, and LimiX for pour point. The mean baseline led for density and flash point. The highest pooled R² was 0.148 for Random Forest on cloud point, so the fitted models are suited to exploratory use.

- [Training status](results/status.json)
- [Metrics](results/metrics.csv) and [held-out predictions](results/out_of_fold_predictions.csv)
- [Artifact registry](results/registry.json)
- [Example interactive raincloud plot](results/plots/BD_Visc/raincloud.html) and [example held-out prediction plot](results/plots/BD_Visc/predicted.html)

Visualization Lab and the export command offer raincloud, ridgeline, parallel coordinates, Taylor, radar, 3D model response, contour, Bland–Altman, predicted vs actual, residual distribution, publication errors, and model-dependent feature importance. Elastic Net and Random Forest supply feature importance for all six properties. Response plots vary two inputs around one recorded context within the hull of workbook-reported input pairs. Agreement limits are descriptive and do not adjust for clustered observations. WebGL layers can be raster-embedded in SVG. Reports exports the workbook audit, filtered records, metrics, held-out predictions, and charts available for the selected run.

## Colab fallback

Open [Biodiesel_Training_Colab.ipynb](Biodiesel_Training_Colab.ipynb) in Google Colab and run its cells in order. Upload [biodiesel_colab_source.zip](biodiesel_colab_source.zip) and the unchanged `WCO_FINAL_dataset.xlsx` when prompted. The notebook installs isolated dependencies, verifies the released LimiX checkpoint, validates the workbook, attempts all models, exports charts and artifacts, and downloads a ZIP. Its last section describes how to point the dashboard at the extracted results. The notebook cells and bundle were validated locally. The hosted Colab run requires a Colab session.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m pip install httpx==0.29.0
.\.venv\Scripts\python.exe -m unittest -v test_project
npm.cmd --prefix web/frontend run build
```

The integration tests exercise workbook alignment, target provenance, fold isolation, preprocessing, evaluation formulas, local artifact reloads, API predictions and warnings, chart and report exports, and a training job submitted through the dashboard API. They use the supplied workbook and locally trained artifacts.
