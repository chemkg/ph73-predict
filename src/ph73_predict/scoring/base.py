"""Scorer interface, prediction context and cluster bootstrap.

A scorer turns a predictor into a :class:`ScoreTable`: one row per scored
unit with a value in [0, 1] (1 = good), a weight and a bootstrap cluster. The
unit set must not depend on the predictor, so two predictors can be compared
unit by unit (:func:`paired`).

>>> import numpy as np
>>> t = ScoreTable("x", pd.DataFrame({"unit": list("abcd"), "cluster": list("aabb"),
...                                   "value": [1, 0, 1, 1], "weight": [1, 1, 1, 1]}))
>>> t.mean()
0.75
>>> u = ScoreTable("x", t.frame.assign(value=[1, 1, 1, 1]))
>>> p = paired(u, t, np.random.default_rng(0), 100)
>>> p.diff, p.fixed, p.broken
(0.25, 1, 0)
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from multiprocessing import Pool
from typing import ClassVar, Iterable

import numpy as np
import pandas as pd

from ph73_predict.config import Config
from ph73_predict.predictors import canonical_prediction

SPLITS = ("train", "dev", "sealed", "all", "open")


@dataclass
class ScoreTable:
    scorer: str
    frame: pd.DataFrame  # unit, cluster, value, weight, plus scorer-specific detail columns

    def mean(self) -> float:
        f = self.frame
        return float((f.value * f.weight).sum() / f.weight.sum()) if len(f) else float("nan")


@dataclass
class Paired:
    diff: float
    lo: float
    hi: float
    fixed: int
    broken: int
    replicates: np.ndarray


def _cluster_sums(frame: pd.DataFrame, col: str) -> tuple:
    g = frame.assign(wv=frame[col] * frame.weight).groupby("cluster")[["wv", "weight"]].sum()
    return g.wv.to_numpy(float), g.weight.to_numpy(float)


def bootstrap(frame: pd.DataFrame, col: str, rng: np.random.Generator, n: int) -> np.ndarray:
    """Weighted mean of ``col`` over ``n`` cluster-bootstrap resamples."""
    s, w = _cluster_sums(frame, col)
    ix = rng.integers(0, len(s), (n, len(s)))
    return s[ix].sum(1) / w[ix].sum(1)


def interval(table: ScoreTable, rng: np.random.Generator, n: int) -> tuple:
    """(mean, lower, upper) with a 95% cluster-bootstrap interval."""
    if not len(table.frame):
        return float("nan"), float("nan"), float("nan")
    lo, hi = np.percentile(bootstrap(table.frame, "value", rng, n), [2.5, 97.5])
    return table.mean(), float(lo), float(hi)


def paired(cand: ScoreTable, base: ScoreTable, rng: np.random.Generator, n: int) -> Paired:
    """Unit-by-unit difference cand - base, with a cluster-bootstrap 95% interval."""
    f = cand.frame[["unit", "cluster", "weight", "value"]].merge(
        base.frame[["unit", "value"]], on="unit", suffixes=("", "_base"), validate="1:1")
    assert len(f) == len(cand.frame) == len(base.frame), "scorers must score the same units"
    f["d"] = f.value - f.value_base
    reps = bootstrap(f, "d", rng, n)
    diff = float((f.d * f.weight).sum() / f.weight.sum())
    lo, hi = np.percentile(reps, [2.5, 97.5])
    return Paired(diff, float(lo), float(hi), int((f.d > 0).sum()), int((f.d < 0).sum()), reps)


class Context:
    """Configuration plus a per-predictor cache of predictions (run in parallel)."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self._cache: dict = {}

    def predict(self, spec: str, smiles: Iterable[str]) -> dict:
        """``{input SMILES: canonical predicted SMILES or None}``."""
        cache = self._cache.setdefault(spec, {})
        todo = sorted({s for s in smiles if s not in cache})
        if todo:
            if self.cfg.processes > 1 and len(todo) > 200:
                with Pool(self.cfg.processes) as pool:
                    out = pool.starmap(canonical_prediction, [(spec, s) for s in todo], chunksize=100)
            else:
                out = [canonical_prediction(spec, s) for s in todo]
            cache.update(zip(todo, out))
        return cache


class Scorer(ABC):
    """One component of the objective. Subclasses set the class attributes and
    implement :meth:`score`; ``params`` come from the config file."""

    name: ClassVar[str]
    label: ClassVar[str]
    independent_of_chemaxon: ClassVar[bool]

    def __init__(self, ctx: Context, **params):
        self.ctx = ctx
        self.cfg = ctx.cfg
        self.params = params

    @abstractmethod
    def score(self, spec: str, split: str) -> ScoreTable:
        """Score predictor ``spec`` on ``split`` (train, dev, sealed or all)."""

    def summary(self, table: ScoreTable) -> dict:
        """Extra numbers for reports (default: none)."""
        return {}


def select_split(frame: pd.DataFrame, split: str, col: str = "split") -> pd.DataFrame:
    """Rows of one split; ``all`` = every row, ``open`` = all but sealed."""
    if split == "all":
        return frame
    if split == "open":
        return frame[frame[col] != "sealed"]
    return frame[frame[col] == split]
