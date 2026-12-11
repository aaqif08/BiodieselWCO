"""Load the primary workbook sheet and audit values against its provenance sheet."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd

FILLED = "final_data_filled"
RAW = "final_data_with_NA"
KEY = "excel_row_in_raw"
IDENTITY = [KEY, "oil_type", "source_id", "src_inferred"]
INPUTS = ["oil_type", "WCO_Dens", "WCO_Visc", "FFA_AN", "T", "t", "MeOH", "Cat"]
TARGETS = ["BD_Visc", "BD_Dens", "Flash", "CV", "Cloud", "Pour"]
OTHER = ["BSFC", "BTE", "CO", "CO2", "Smoke", "NOx", "HC"]
NAMES = dict(zip(INPUTS + TARGETS, [
    "Feedstock", "Feedstock density", "Feedstock viscosity", "FFA / acid number",
    "Reaction temperature", "Reaction time", "Methanol-to-oil ratio", "Catalyst loading",
    "Biodiesel viscosity", "Biodiesel density", "Flash point", "Calorific value",
    "Cloud point", "Pour point",
]))
# Units interpreted from the property names and value scales. The workbook provides
# no unit definitions, test temperatures, catalyst basis, or publication bibliography.
UNITS = dict(zip(INPUTS + TARGETS, [
    None, "kg/m³", "mm²/s", "workbook scale", "°C", "min", "ratio (workbook scale)",
    "workbook scale", "mm²/s", "kg/m³", "°C", "MJ/kg", "°C", "°C",
]))
LIMITATION = (
    "Workbook-reported values and source IDs lack a bibliography and unit definitions. "
    "Units are inferred where indicated. Sample-level pairing, test conditions, and source "
    "measurements could not be independently verified. For exploratory research only."
)


def numeric(series):
    return pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan)


def dataset_version(file):
    if isinstance(file, bytes):
        return sha256(file).hexdigest()
    return sha256(Path(file).read_bytes()).hexdigest()


def load_book(file):
    if isinstance(file, bytes):
        file = BytesIO(file)
    book = pd.read_excel(file, sheet_name=[FILLED, RAW], engine="openpyxl")
    filled, raw = book[FILLED], book[RAW]
    required = set(IDENTITY + INPUTS + TARGETS)
    for name, frame in book.items():
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"{name} is missing {', '.join(sorted(missing))}")
        if frame.empty or frame[KEY].isna().any() or not frame[KEY].is_unique:
            raise ValueError(f"{name} requires a unique record ID on every row")
    if set(filled[KEY]) != set(raw[KEY]):
        raise ValueError("Record IDs differ across workbook sheets")
    raw = raw.set_index(KEY).loc[filled[KEY]].reset_index()
    if not filled[IDENTITY].equals(raw[IDENTITY]):
        raise ValueError("Feedstock or publication provenance differs between aligned records")
    return filled, raw


def measurements(filled, raw):
    """Mask workbook-filled values. Use the reported original where a value changed."""
    observed = filled.copy()
    for column in set(INPUTS[1:] + TARGETS + OTHER).intersection(filled, raw):
        original = numeric(raw[column])
        prepared = numeric(filled[column])
        observed[column] = prepared.where(prepared.eq(original), original)
    return observed


def known_sources(frame):
    sources = frame["source_id"].astype("string").str.strip()
    return sources.notna() & ~sources.str.upper().isin(["", "[UNK]", "UNK", "UNKNOWN", "NA", "N/A"])


def eligible(filled, raw, target):
    if target not in TARGETS:
        raise ValueError(f"Unsupported fuel-property target {target}")
    observed = measurements(filled, raw)
    data = observed.loc[observed[target].notna() & known_sources(observed)].copy()
    data["source_id"] = data["source_id"].astype(str).str.strip()
    # Collapse indistinguishable target/input rows within the same publication.
    return data.drop_duplicates(subset=["source_id", *INPUTS, target]).reset_index(drop=True)


def dataset_report(filled, raw, digest):
    observed = measurements(filled, raw)
    fields = []
    for column in [c for c in INPUTS[1:] + TARGETS + OTHER if c in observed]:
        reported = observed[column]
        prepared = numeric(filled[column])
        field = {
            "column": column, "name": NAMES.get(column, column), "unit": UNITS.get(column),
            "reported": int(reported.count()), "missing": int(reported.isna().sum()),
            "workbook_filled": int((reported.isna() & prepared.notna()).sum()),
            "altered_reported": int((reported.notna() & prepared.ne(reported)).sum()),
            "range": [float(reported.min()), float(reported.max())] if reported.count() else None,
        }
        if column in TARGETS:
            data = eligible(filled, raw, column)
            field.update(evaluation_records=len(data), publication_groups=int(data.source_id.nunique()),
                         excluded_unknown_source=int((reported.notna() & ~known_sources(observed)).sum()),
                         collapsed_equivalent_rows=int(
                             (reported.notna() & known_sources(observed)).sum() - len(data)))
        fields.append(field)
    return {
        "dataset_sha256": digest, "primary_sheet": FILLED, "provenance_sheet": RAW,
        "alignment": dict(key=KEY, identity_columns=IDENTITY, verified=True),
        "records": len(filled), "publication_groups": int(filled.loc[known_sources(filled), "source_id"].nunique()),
        "unknown_publication_records": int((~known_sources(filled)).sum()),
        "inferred_publication_records": int(filled.src_inferred.eq(True).sum()),
        "feedstocks": {str(k): int(v) for k, v in filled.oil_type.value_counts().items()},
        "fields": fields, "limitations": LIMITATION,
    }
