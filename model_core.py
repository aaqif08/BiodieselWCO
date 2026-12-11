"""Shared, package-independent preprocessing and publication-held-out splits."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from data_utils import INPUTS


def group_folds(groups, count):
    """Balance fold sizes greedily while keeping every publication intact."""
    labels = np.asarray(groups, dtype=str)
    unique, sizes = np.unique(labels, return_counts=True)
    order = np.argsort(-sizes, kind="stable")
    partitions = [[] for _ in range(count)]
    loads = [0] * count
    for index in order:
        fold = min(range(count), key=loads.__getitem__)
        partitions[fold].append(unique[index])
        loads[fold] += sizes[index]
    for partition in partitions:
        held_out = np.isin(labels, partition)
        yield np.flatnonzero(~held_out), np.flatnonzero(held_out)


class FeaturePreprocessor:
    def __init__(self, scale):
        self.scale = scale

    def fit(self, frame):
        numbers = frame[INPUTS[1:]]
        self.medians = numbers.median().fillna(0)
        values = numbers.fillna(self.medians)
        self.centers = values.mean() if self.scale else pd.Series(0, index=numbers.columns)
        self.scales = values.std(ddof=0).replace(0, 1) if self.scale else pd.Series(1, index=numbers.columns)
        self.categories = sorted(frame.oil_type.fillna("(missing)").astype(str).unique())
        return self

    def transform(self, frame):
        numbers = (frame[INPUTS[1:]].fillna(self.medians) - self.centers) / self.scales
        oil = frame.oil_type.fillna("(missing)").astype(str).to_numpy()
        categories = np.equal(oil[:, None], np.asarray(self.categories)[None, :])
        return np.column_stack((numbers.to_numpy(dtype=float), categories))

    def fit_transform(self, frame):
        return self.fit(frame).transform(frame)


@dataclass
class PreparedRegressor:
    pre: FeaturePreprocessor
    estimator: object

    def predict(self, frame):
        return self.estimator.predict(self.pre.transform(frame))


@dataclass
class MeanRegressor:
    value: float

    def predict(self, frame):
        return np.full(len(frame), self.value)
