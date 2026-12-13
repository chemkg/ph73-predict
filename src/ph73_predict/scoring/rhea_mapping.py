"""Agreement with Rhea's per-molecule pH 7.3 mapping (``chebi_pH7_3_mapping.tsv``).

**This is agreement with ChemAxon, not chemical truth.** Every row of that file
that maps an entry to a *different* ChEBI entity is labelled ``computation``
(reportedly ChemAxon); the ``curation`` rows all map entries to themselves. A
rule that fixes a real ChemAxon error loses points here, so the default weight
is low.

``match: id`` looks the predicted structure up in ChEBI (falling back to the
source entry, as Rhea's file does) and compares ChEBI IDs; ``match: structure``
compares canonical SMILES. ``rows: changed`` (the default) scores only rows
where Rhea maps to a different entity; on all rows "change nothing" already
scores ~0.92. Bootstrap clusters are target IDs.
"""

import pandas as pd

from ph73_predict.data import chebi_index, load_bench
from ph73_predict.scoring.base import Scorer, ScoreTable, select_split


def lookup_id(pred, src: str, tgt: str, idx: dict) -> str:
    """ChEBI ID of a predicted structure: Rhea's target if it has that structure,
    else the lowest matching ID, else the source ID.

    >>> lookup_id("CC(=O)[O-]", "15366", "30089", {"CC(=O)[O-]": {"30089", "1"}})
    '30089'
    >>> lookup_id("CC", "15366", "30089", {})
    '15366'
    """
    ids = idx.get(pred, ())
    if tgt in ids:
        return tgt
    return sorted(ids)[0] if ids else src


class RheaMappingScorer(Scorer):
    name = "rhea_mapping"
    label = "Rhea pH 7.3 mapping (= ChemAxon's choices)"
    independent_of_chemaxon = False

    def score(self, spec: str, split: str) -> ScoreTable:
        if not hasattr(self, "_bench"):
            self._bench = load_bench(self.cfg)
            self._idx = chebi_index(self.cfg)
        b = select_split(self._bench, split)
        if self.params.get("rows", "changed") == "changed":
            b = b[~b.identity]
        b = b.copy()
        pred = self.ctx.predict(spec, b.src_can)
        b["pred"] = b.src_can.map(pred)
        b["pred_id"] = [lookup_id(p, s, t, self._idx) for p, s, t in zip(b.pred, b.src, b.tgt)]
        if self.params.get("match", "id") == "id":
            b["value"] = (b.pred_id == b.tgt).astype(float)
        else:
            b["value"] = (b.pred == b.tgt_can).astype(float)
        return ScoreTable(self.name, b.assign(unit=b.src + ">" + b.tgt, cluster=b.tgt, weight=1.0))

    def summary(self, table: ScoreTable) -> dict:
        return {"n": len(table.frame)}


def disagreements(table: ScoreTable, names: pd.Series) -> pd.DataFrame:
    """Rows where the predictor and Rhea pick different ChEBI IDs."""
    f = table.frame[table.frame.value == 0].copy()
    f["pred_name"] = f.pred_id.map(names)
    f["kind"] = ["rules pick another ChEBI entity" if p != s else "rules miss the change"
                 for p, s in zip(f.pred_id, f.src)]
    return f[["src", "src_name", "tgt", "tgt_name", "pred_id", "pred_name", "kind", "split", "tgt_can", "pred"]]
