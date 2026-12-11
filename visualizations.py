"""Scientific plots of workbook-reported values, held-out errors, and model responses."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.io import write_images
from scipy.spatial import Delaunay, QhullError
from scipy.stats import gaussian_kde

from data_utils import KEY, NAMES, TARGETS, UNITS, dataset_version, eligible, load_book, measurements
from model_registry import feature_frame, load_model, read_registry

DATA_PLOTS = ["raincloud", "ridgeline", "parallel"]
EVAL_PLOTS = ["taylor", "radar", "bland", "predicted", "residual", "publication", "importance"]
RESPONSE_PLOTS = ["surface", "contour"]
COLORS = ["#087F75", "#355C9A", "#B45A31", "#8B5D92", "#577939",
          "#A44364", "#324C61", "#936631", "#6562A8"]
TITLES = {
    "raincloud": "Raincloud", "ridgeline": "Ridgeline", "parallel": "Parallel coordinates",
    "taylor": "Taylor diagram", "radar": "Model comparison radar", "surface": "3D response surface",
    "contour": "Response contour", "bland": "Bland–Altman", "predicted": "Predicted vs actual",
    "residual": "Residual distribution", "publication": "Error by publication",
    "importance": "Feature importance",
}


def label(column):
    unit = UNITS.get(column)
    return f"{NAMES.get(column, column)} ({unit})" if unit else NAMES.get(column, column)


def styled(figure, title, x=None, y=None):
    figure.update_layout(template="plotly_white", title=title, xaxis_title=x, yaxis_title=y,
                         colorway=COLORS, font=dict(family="Inter, Arial", color="#22364c"),
                         margin=dict(l=72, r=36, t=65, b=60), legend=dict(orientation="h"))
    return figure


def data_plot(kind, frame, target, fields=None):
    if kind == "parallel":
        fields = fields or ["T", "MeOH", target]
        fields = list(dict.fromkeys(fields))
        if len(fields) < 2 or any(c not in frame or c not in UNITS or not UNITS[c] for c in fields):
            raise ValueError("Select at least two numerical properties")
        rows = frame.dropna(subset=fields + ["oil_type"])
        if rows.empty:
            raise ValueError("No rows contain all selected measurements")
        codes, categories = pd.factorize(rows.oil_type, sort=True)
        palette = [COLORS[i % len(COLORS)] for i in range(len(categories))]
        colorscale = [[(i + offset) / len(categories), color]
                      for i, color in enumerate(palette) for offset in (0, 1)]
        dimensions = [dict(label=label(c), values=rows[c].tolist()) for c in fields]
        trace = go.Parcoords(dimensions=dimensions,
                             line=dict(color=codes.tolist(), colorscale=colorscale, cmin=-0.5,
                                       cmax=len(categories) - 0.5, showscale=True,
                                       colorbar=dict(tickvals=list(range(len(categories))), ticktext=categories.tolist())))
        return styled(go.Figure(trace), f"Parallel coordinates · {len(rows)} complete records")

    rows = frame.dropna(subset=[target, "oil_type"])
    if rows.empty:
        raise ValueError("This property has no reported values for the selected feedstock")
    figure = go.Figure()
    labels, positions = [], []
    for i, (oil, records) in enumerate(rows.groupby("oil_type")):
        values = records[target].to_numpy()
        color = COLORS[i % len(COLORS)]
        levels = np.full(len(values), i)
        labels.append(f"{oil} ({len(values)})")
        positions.append(i)
        if kind == "raincloud":
            if len(values) > 1 and np.ptp(values) > 0:
                figure.add_trace(go.Violin(x=values.tolist(), y=(levels + 0.03).tolist(),
                                           orientation="h", side="positive", width=0.65, points=False,
                                           spanmode="hard", line_color=color, name=oil, showlegend=False))
            figure.add_trace(go.Box(x=values.tolist(), y=levels.tolist(), orientation="h", width=0.15,
                                    boxpoints=False, marker_color=color, name=oil, showlegend=False))
            jitter = np.random.default_rng(i).uniform(-0.28, -0.11, len(values))
            point_y = levels + jitter
        else:
            if len(values) > 1 and np.ptp(values) > 0:
                grid = np.linspace(values.min(), values.max(), 120)
                density = gaussian_kde(values)(grid)
                shape_x = [float(grid[0]), *grid.tolist(), float(grid[-1])]
                shape_y = [i, *(i + 0.85 * density / density.max()).tolist(), i]
                figure.add_trace(go.Scatter(x=shape_x, y=shape_y, fill="toself", mode="lines",
                                            line_color=color, name=oil, showlegend=False,
                                            hoverinfo="skip", opacity=0.65))
            point_y = levels
        figure.add_trace(go.Scatter(x=values.tolist(), y=point_y.tolist(), mode="markers",
                                    marker=dict(color=color, size=6, opacity=0.7), name=oil, showlegend=False,
                                    text=[f"{r.source_id} · row {getattr(r, KEY)}" for r in records.itertuples()]))
    figure.update_yaxes(tickvals=positions, ticktext=labels)
    return styled(figure, f"{TITLES[kind]} · {len(rows)} reported values", label(target), "Feedstock (records)")


def evaluation_plot(kind, target, model, metrics, predictions, importance):
    scores = metrics.loc[metrics.target.eq(target)]
    oof = predictions.loc[predictions.target.eq(target)]
    selected = oof.loc[oof.model.eq(model)]
    unit = UNITS[target]
    title = f"{TITLES[kind]} · {NAMES[target]}"
    if oof.empty:
        raise ValueError("This target has no held-out predictions in the selected run")
    if kind == "radar":
        if len(scores) < 2 or scores["r2"].isna().any():
            raise ValueError("Radar requires at least two models with defined metrics")
        axes = ["R² skill", "RMSE", "MAE"]
        radians = scores[["r2", "rmse", "mae"]].copy()
        # Map R² monotonically onto the radial scale, including negative values.
        # Hover labels retain the original metrics for the selected target.
        radians["r2"] = 1 / (2 - radians["r2"])
        for metric in ["rmse", "mae"]:
            errors = radians[metric]
            limit = errors.max()
            radians[metric] = 1 - 0.75 * errors / limit if limit > 0 else 1.0
        fig = go.Figure()
        for idx, row in scores.iterrows():
            raw = row[["r2", "rmse", "mae"]].astype(float).tolist()
            r = radians.loc[idx].tolist()
            fig.add_trace(go.Scatterpolar(r=r + [r[0]], theta=axes + [axes[0]], name=row.model,
                                          mode="lines+markers", customdata=raw + [raw[0]],
                                          hovertemplate="%{theta}: %{customdata:.4g}<extra>%{fullData.name}</extra>"))
        fig.update_layout(polar=dict(radialaxis=dict(range=[0, 1])))
        return styled(fig, title + " · higher radial scores are better")
    if kind == "taylor":
        reference = float(oof.loc[oof.model.eq(oof.model.iloc[0]), "observed"].std(ddof=0))
        if not reference:
            raise ValueError("Taylor diagram requires nonconstant observations")
        fig = go.Figure(go.Scatterpolar(r=[reference], theta=[0], mode="markers", name="Observed"))
        radii = [reference]
        for name, rows in oof.groupby("model"):
            sd = float(rows.predicted.std(ddof=0))
            if sd <= 1e-12:
                continue
            correlation = float(np.corrcoef(rows.observed, rows.predicted)[0, 1])
            centered = float(np.std(rows.predicted - rows.observed, ddof=0))
            angle = float(np.degrees(np.arccos(np.clip(correlation, -1, 1))))
            fig.add_trace(go.Scatterpolar(r=[sd], theta=[angle], mode="markers", name=name,
                                         marker=dict(size=11), customdata=[[correlation, centered]],
                                         hovertemplate="Standard deviation %{r:.3g}<br>Correlation %{customdata[0]:.3g}"
                                                       "<br>Centered RMSE %{customdata[1]:.3g}<extra>%{fullData.name}</extra>"))
            radii.append(sd)
        if len(radii) == 1:
            raise ValueError("Taylor diagram requires at least one nonconstant prediction series")
        top = max(radii) * 1.2
        for distance in np.linspace(top / 5, top, 5):
            phi = np.linspace(0, np.pi * 2, 240)
            x, y = reference + distance * np.cos(phi), distance * np.sin(phi)
            theta, radius = np.degrees(np.arctan2(y, x)), np.hypot(x, y)
            show = (theta >= 0) & (radius <= top)
            fig.add_trace(go.Scatterpolar(r=np.where(show, radius, np.nan).tolist(), theta=theta.tolist(),
                                          mode="lines", line=dict(color="#B5C2CC", dash="dot"),
                                          name=f"Centered RMSE {distance:.3g} {unit}", showlegend=False))
        correlations = np.array([1, 0.9, 0.7, 0.5, 0, -0.5, -0.7, -0.9, -1])
        fig.update_layout(polar=dict(sector=[0, 180],
                                     angularaxis=dict(tickvals=np.degrees(np.arccos(correlations)).tolist(),
                                                      ticktext=[str(x) for x in correlations]),
                                     radialaxis=dict(range=[0, top])))
        return styled(fig, title + f" · radial SD ({unit}), angle from correlation")

    if selected.empty:
        raise ValueError("Select a model with held-out predictions for this target")
    observed, predicted, error = selected.observed, selected.predicted, selected.error
    title += " · " + model.replace("_", " ")
    hover = (selected.source_id.astype(str) + " · row " + selected[KEY].astype(str)).tolist()
    if kind == "predicted":
        bounds = [float(min(observed.min(), predicted.min())), float(max(observed.max(), predicted.max()))]
        fig = go.Figure(go.Scatter(x=observed.tolist(), y=predicted.tolist(), text=hover, mode="markers"))
        fig.add_trace(go.Scatter(x=bounds, y=bounds, mode="lines", line=dict(dash="dash"), name="Identity"))
        return styled(fig, title, f"Reported ({unit})", f"Held-out prediction ({unit})")
    if kind == "bland":
        mean = float(error.mean())
        sd = float(error.std(ddof=1))
        fig = go.Figure(go.Scatter(x=((observed + predicted) / 2).tolist(), y=error.tolist(),
                                   mode="markers", text=hover))
        for level, annotation in [(mean, "Mean bias"), (mean + 1.96 * sd, "+1.96 SD"),
                                  (mean - 1.96 * sd, "−1.96 SD")]:
            fig.add_hline(y=level, annotation_text=f"{annotation} ({level:.3g})", line_dash="dash")
        return styled(fig, title + " · descriptive agreement limits",
                      f"Mean of observed and predicted ({unit})", f"Predicted minus observed ({unit})")
    if kind == "residual":
        return styled(go.Figure(go.Histogram(x=error.tolist())), title, f"Prediction error ({unit})", "Count")
    if kind == "publication":
        groups = (selected.assign(abs_error=error.abs()).groupby("source_id").abs_error
                  .agg(["mean", "size"]).sort_values("mean", ascending=False))
        trace = go.Bar(x=groups.index.tolist(), y=groups["mean"].tolist(), customdata=groups["size"].tolist(),
                       hovertemplate="%{x}: MAE %{y:.3g}<br>N=%{customdata}<extra></extra>")
        return styled(go.Figure(trace), title, "Publication identifier", f"MAE ({unit})")
    if kind == "importance":
        values = importance.loc[importance.target.eq(target) & importance.model.eq(model)].sort_values("importance")
        if values.empty:
            raise ValueError("The selected model has no supported feature-importance output")
        trace = go.Bar(x=values.importance.tolist(), y=values.feature.tolist(), orientation="h")
        return styled(go.Figure(trace), title, str(values.method.iloc[0]), "Transformed feature")
    raise ValueError(f"Unknown evaluation plot {kind}")


def response_plot(kind, frame, target, pipe, metadata, x="T", y="t"):
    numeric = {f["column"] for f in metadata["features"] if f["type"] == "number"}
    if x == y or x not in numeric or y not in numeric:
        raise ValueError("Select two different numeric model inputs")
    pairs = frame.dropna(subset=[x, y]).copy()
    points = pairs[[x, y]].drop_duplicates().to_numpy()
    if len(points) < 4:
        raise ValueError("Too few distinct measured input pairs for a response grid")
    try:
        triangulation = Delaunay(points)
    except QhullError as exc:
        raise ValueError("Measured input pairs do not span a two-dimensional region") from exc
    x_grid = np.linspace(points[:, 0].min(), points[:, 0].max(), 27)
    y_grid = np.linspace(points[:, 1].min(), points[:, 1].max(), 27)
    xx, yy = np.meshgrid(x_grid, y_grid)
    supported = triangulation.find_simplex(np.c_[xx.ravel(), yy.ravel()]) >= 0
    xs, ys = xx.ravel()[supported], yy.ravel()[supported]
    feature_names = [f["column"] for f in metadata["features"]]
    reference = pairs.loc[pairs[feature_names].notna().sum(axis=1).idxmax()]
    context = reference[feature_names].to_dict()
    scenarios = [dict(context, **{x: a, y: b}) for a, b in zip(xs, ys)]
    z = np.full(xx.size, np.nan)
    z[supported] = pipe.predict(feature_frame(metadata, scenarios))
    z_grid = z.reshape(xx.shape).tolist()
    common = dict(x=x_grid.tolist(), y=y_grid.tolist(), z=z_grid, colorscale="Teal",
                  colorbar=dict(title=UNITS[target]), connectgaps=False)
    fig = go.Figure(go.Surface(**common) if kind == "surface" else go.Contour(**common))
    if kind == "contour":
        fig.add_trace(go.Scatter(x=pairs[x].tolist(), y=pairs[y].tolist(), mode="markers",
                                 name="Measured input pairs", marker=dict(color="#213345", size=5, opacity=0.65)))
    else:
        fig.update_layout(scene=dict(
            xaxis_title=label(x), yaxis_title=label(y), zaxis_title=label(target),
            domain=dict(y=[0.13, 1]), camera=dict(eye=dict(x=1.45, y=1.45, z=0.93)),
        ))
    model = metadata["model"].replace("_", " ")
    title = f"{TITLES[kind]} · {NAMES[target]} · {model}<br><sup>Scenario anchored to row {reference[KEY]} "
    title += f"({reference.oil_type}) within the observed input-pair hull</sup>"
    return styled(fig, title, label(x), label(y))


def read_results(directory):
    frames = []
    for name, columns in (
        ("metrics", ["target", "model"]), ("out_of_fold_predictions", ["target", "model"]),
        ("feature_importance", ["target", "model"]),
    ):
        file = Path(directory) / f"{name}.csv"
        frames.append(pd.read_csv(file) if file.is_file() else pd.DataFrame(columns=columns))
    return frames


def export_charts(file, directory, target="BD_Visc", formats=("html", "png", "svg")):
    directory = Path(directory)
    filled, raw = load_book(file)
    frame = measurements(filled, raw)
    registry = read_registry(directory)
    artifacts = [a for a in registry["artifacts"] if a["target"] == target
                 and a["dataset_sha256"] == dataset_version(file)]
    primary = next((a for a in artifacts if a["model"] == "Random_Forest"), None)
    primary = primary or next((a for a in artifacts if a["model"] == "TabM"), None)
    primary = primary or (artifacts[0] if artifacts else None)
    scores, oof, importance = read_results(directory)
    figures, errors = {}, {}
    for kind in DATA_PLOTS:
        try:
            figures[kind] = data_plot(kind, frame, target)
        except ValueError as exc:
            errors[kind] = str(exc)
    if primary:
        for kind in EVAL_PLOTS:
            try:
                selected_model = primary["model"]
                if kind == "importance":
                    supported = importance.loc[importance.target.eq(target), "model"]
                    if not supported.eq(selected_model).any():
                        selected_model = next(iter(supported), selected_model)
                figures[kind] = evaluation_plot(kind, target, selected_model, scores, oof, importance)
            except ValueError as exc:
                errors[kind] = str(exc)
        try:
            model = load_model(directory, primary)
            for kind in RESPONSE_PLOTS:
                figures[kind] = response_plot(kind, eligible(filled, raw, target), target, model, primary)
        except (ValueError, ImportError, RuntimeError) as exc:
            errors["response"] = str(exc)
    else:
        errors["evaluation"] = "No evaluated model associated with this workbook and target"
    out = directory / "plots" / target
    out.mkdir(parents=True, exist_ok=True)
    if "html" in formats:
        for name, fig in figures.items():
            fig.write_html(out / f"{name}.html", include_plotlyjs="directory")
    for fmt in ("png", "svg"):
        if fmt in formats and figures:
            try:
                write_images(fig=list(figures.values()), file=[out / f"{name}.{fmt}" for name in figures],
                             width=950, height=680)
            except Exception as exc:
                errors[fmt] = f"{type(exc).__name__}: {exc}"
    from train_all import write_json

    write_json(out / "plot_status.json", dict(plots=list(figures), notes=errors))
    return errors


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", default="WCO_FINAL_dataset.xlsx")
    parser.add_argument("--results", default="results")
    parser.add_argument("--targets", nargs="+", choices=TARGETS, default=TARGETS)
    parser.add_argument("--formats", nargs="+", choices=["html", "png", "svg"], default=["html", "png", "svg"])
    args = parser.parse_args()
    for target in args.targets:
        print(target, export_charts(args.file, args.results, target, args.formats), flush=True)
