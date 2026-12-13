"""Pluggable scorers and the combined objective."""

from ph73_predict.scoring.base import Context, Scorer, ScoreTable, interval, paired
from ph73_predict.scoring.iupac import IupacPkaScorer
from ph73_predict.scoring.objective import Objective
from ph73_predict.scoring.reactions import ProtonReleaseScorer, ReactionBreakageScorer, ReactionInvarianceScorer
from ph73_predict.scoring.rhea_mapping import RheaMappingScorer

BUILTIN_SCORERS = {s.name: s for s in (IupacPkaScorer, RheaMappingScorer, ReactionInvarianceScorer,
                                       ReactionBreakageScorer, ProtonReleaseScorer)}

__all__ = ["BUILTIN_SCORERS", "Context", "Objective", "Scorer", "ScoreTable", "interval", "paired"]
