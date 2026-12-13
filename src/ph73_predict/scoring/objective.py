"""The combined objective: a weighted mean of the enabled scorers.

``combined = sum(w_i * s_i) / sum(w_i)`` over enabled scorers. The same object
serves the hill-climb's accept/reject step (:meth:`Objective.compare`) and the
``score``/``benchmark`` commands, which report every component separately.

Paired comparison: each scorer's unit-by-unit difference is bootstrapped by
its own clusters; the combined difference's interval comes from summing the
weighted replicate differences.
"""

import datetime
import importlib
from dataclasses import dataclass

import numpy as np

from ph73_predict.config import Config
from ph73_predict.scoring.base import Context, Paired, ScoreTable, interval, paired


def _scorer_class(name: str, cls: str):
    from ph73_predict.scoring import BUILTIN_SCORERS

    if cls:
        module, attr = cls.split(":")
        return getattr(importlib.import_module(module), attr)
    return BUILTIN_SCORERS[name]


@dataclass
class Comparison:
    candidate: str
    baseline: str
    split: str
    per_scorer: dict  # name -> Paired
    combined: Paired
    verdict: str


class Objective:
    def __init__(self, cfg: Config, scorers: list = None):
        self.cfg = cfg
        self.ctx = Context(cfg)
        names = scorers or cfg.enabled_scorers()
        self.scorers = {n: _scorer_class(n, cfg.scorers[n].cls)(self.ctx, **cfg.scorers[n].params) for n in names}
        self.weights = {n: cfg.scorers[n].weight for n in names}

    def check_split(self, split: str, unseal: bool) -> str:
        """The sealed split is for final scores only; each use is logged.
        Returns the split to score: ``all`` becomes ``open`` (train + dev) unless unsealed."""
        if split == "sealed" and not unseal:
            raise ValueError("the sealed split is for the final score only; pass --unseal")
        if unseal and split in ("sealed", "all"):
            self.cfg.data_dir.mkdir(exist_ok=True)
            with self.cfg.path("unseal.log").open("a") as f:
                f.write(f"{datetime.datetime.now().isoformat()}\t{split}\n")
        return "open" if split == "all" and not unseal else split

    def evaluate(self, spec: str, split: str) -> dict:
        """``{scorer name: ScoreTable}`` on ``split`` (``open`` = train + dev)."""
        return {n: s.score(spec, split) for n, s in self.scorers.items()}

    def combined(self, tables: dict) -> float:
        w = sum(self.weights[n] for n in tables)
        return sum(self.weights[n] * t.mean() for n, t in tables.items()) / w if w else float("nan")

    def report(self, spec: str, tables: dict) -> list:
        """One row per scorer plus the combined objective."""
        rng = np.random.default_rng(self.cfg.seed)
        rows = []
        for n, t in tables.items():
            m, lo, hi = interval(t, rng, self.cfg.bootstrap_n)
            s = self.scorers[n]
            rows.append(dict(predictor=spec, scorer=n, weight=self.weights[n], score=m, lo=lo, hi=hi,
                             independent_of_chemaxon=s.independent_of_chemaxon, **s.summary(t)))
        rows.append(dict(predictor=spec, scorer="combined", weight=sum(self.weights.values()),
                         score=self.combined(tables)))
        return rows

    def compare(self, candidate: str, baseline: str, split: str) -> Comparison:
        rng = np.random.default_rng(self.cfg.seed)
        cand, base = self.evaluate(candidate, split), self.evaluate(baseline, split)
        per = {n: paired(cand[n], base[n], rng, self.cfg.bootstrap_n) for n in self.scorers}
        w = np.array([self.weights[n] for n in per])
        reps = np.stack([p.replicates for p in per.values()])
        comb_reps = (w[:, None] * reps).sum(0) / w.sum()
        comb_diff = float(sum(self.weights[n] * p.diff for n, p in per.items()) / w.sum())
        lo, hi = np.percentile(comb_reps, [2.5, 97.5])
        combined = Paired(comb_diff, float(lo), float(hi), sum(p.fixed for p in per.values()),
                          sum(p.broken for p in per.values()), comb_reps)
        return Comparison(candidate, baseline, split, per, combined, self._verdict(per, combined))

    def _verdict(self, per: dict, combined: Paired) -> str:
        vetoed = [n for n in self.cfg.veto if n in per and per[n].hi < 0]
        if vetoed:
            return f"REJECT (significant regression on {', '.join(vetoed)})"
        gain = combined.lo > 0 if self.cfg.combined_rule == "ci" else combined.diff > 0
        if gain:
            return "ACCEPT"
        if combined.hi < 0:
            return "REJECT (worse)"
        return "NO CLEAR CHANGE (within noise)"

