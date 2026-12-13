"""Scorers on the miniature data directory (see conftest.py)."""

from pathlib import Path

import pytest

import pandas as pd

from ph73_predict.scoring import Objective
from ph73_predict.scoring.reactions import ReactionBreakageScorer

SCORERS = ["rhea_mapping", "reaction_invariance", "reaction_breakage"]


@pytest.fixture
def objective(cfg):
    return Objective(cfg, SCORERS)


def test_group_pairs_built(cfg):
    pairs = pd.read_csv(cfg.path("group_pairs.tsv"), sep="\t", dtype=str)
    assert set(pairs.master) == {"13065", "99999"}


@pytest.mark.parametrize("predictor,expected", [
    # the rules deprotonate acetic acid, as Rhea does; identity misses it
    ("default", {"rhea_mapping": 1.0, "reaction_invariance": 1.0, "reaction_breakage": 1.0}),
    ("identity", {"rhea_mapping": 0.0, "reaction_invariance": 1.0, "reaction_breakage": 1.0}),
])
def test_component_scores(objective, predictor, expected):
    tables = objective.evaluate(predictor, "all")
    assert {n: t.mean() for n, t in tables.items()} == expected


def test_breakage_counts_reactions(cfg, objective):
    """Neutralising everything breaks ATP hydrolysis but not peptide hydrolysis."""
    from ph73_predict.scoring.base import Context

    s = ReactionBreakageScorer(Context(cfg))
    t = s.score(str(Path(__file__).parent / "neutralise.py"), "all")
    f = t.frame.set_index("chebi")
    assert f.loc["30616", "n_break"] == 1  # ATP(4-) -> neutral ATP
    assert not f.loc["15377", "breaks"]  # water unchanged
    # a zwitterion and its neutral form have the same charge and H count
    assert not f.loc["57949", "breaks"]
    assert s.summary(t)["reactions_broken_jointly"] == 1


def test_compare_identical_is_no_change(objective):
    c = objective.compare("default", "default", "all")
    assert c.combined.diff == 0
    assert c.verdict.startswith("NO CLEAR CHANGE")
