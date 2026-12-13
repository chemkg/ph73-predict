"""Measured pKa (IUPAC Digitized pKa Dataset): the main independent ground truth.

For each neutral molecule the expected net charge at the pH is

    charge = #(pKaH > pH) - #(pKa < pH)

from its measured macro pKas (pKaH = conjugate acid of a base). This checks the
charge state, not which atom carries it. Kept only: 20-30 °C, water, not
"Uncertain", no pK within ``band`` of the pH, and a pKa list at least as long
as the number of ionisable groups (otherwise the expected charge is unreliable).

With ``exclude_training: true``, molecules in the measured pKa extracts the
clean-room rules were derived from (``exp_pka.tsv``) are dropped.

Split by InChIKey: 25% train, 25% dev, 50% sealed (as in chemrof PR #102).
The dataset is CC BY-NC 4.0: it is cloned into the data directory and only
aggregate scores are published.

>>> expected_charge([("acid", 4.8), ("base", 9.6)], 7.3)  # glycine
0
>>> expected_charge([("acid", 2.1), ("acid", 7.2), ("acid", 12.3)], 7.3)
-2
>>> iupac_split("QNAYBMKLOCPYGJ-REOHCLBHSA-N")
'sealed'
"""

import hashlib

import numpy as np
import pandas as pd
from rdkit import Chem

from ph73_predict.groups import IUPAC_SITES
from ph73_predict.scoring.base import Scorer, ScoreTable, select_split

CSV = ("iupac", "iupac_high-confidence_v2_4.csv")


def expected_charge(pks: list, ph: float) -> int:
    return sum(1 for k, v in pks if k == "base" and v > ph) - sum(1 for k, v in pks if k == "acid" and v < ph)


def iupac_split(inchikey: str) -> str:
    if int(hashlib.md5(("iupac:" + inchikey).encode()).hexdigest(), 16) % 2:
        return "sealed"
    return "train" if int(hashlib.sha1(("iupac-train:" + inchikey).encode()).hexdigest(), 16) % 2 else "dev"


def load_iupac(path, ph: float, band: float, temperature: tuple) -> pd.DataFrame:
    """Usable molecules: smiles, charge, inchikey, split."""
    d = pd.read_csv(path, dtype=str)
    d["T"] = pd.to_numeric(d["T"], errors="coerce")
    d["pka_value"] = pd.to_numeric(d.pka_value, errors="coerce")
    d = d[d.pka_type.str.fullmatch(r"pKaH?\d*", na=False)]
    d = d[d["T"].between(*temperature) & d.cosolvent.isna() & (d.assessment != "Uncertain")]
    d = d.dropna(subset=["pka_value", "SMILES"])
    d["kind"] = np.where(d.pka_type.str.startswith("pKaH"), "base", "acid")
    g = d.groupby(["SMILES", "pka_type", "kind"]).pka_value.median().reset_index()
    rows = []
    for smi, x in g.groupby("SMILES"):
        m = Chem.MolFromSmiles(smi)
        if m is None or Chem.GetFormalCharge(m) != 0 or "." in smi:
            continue
        pks = list(zip(x.kind, x.pka_value))
        n_sites = sum(len(m.GetSubstructMatches(p)) for p in IUPAC_SITES)
        if len(pks) < n_sites or any(abs(v - ph) < band for _, v in pks):
            continue
        key = Chem.MolToInchiKey(m)
        rows.append(dict(smiles=Chem.MolToSmiles(m), charge=expected_charge(pks, ph), inchikey=key,
                         split=iupac_split(key)))
    return pd.DataFrame(rows).drop_duplicates("smiles")


def net_charge(smiles):
    m = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    return Chem.GetFormalCharge(m) if m is not None else None


class IupacPkaScorer(Scorer):
    name = "iupac_pka"
    label = "measured pKa (IUPAC): net charge matches"
    independent_of_chemaxon = True

    def molecules(self) -> pd.DataFrame:
        if not hasattr(self, "_mols"):
            mols = load_iupac(self.cfg.path(*CSV), self.cfg.ph, self.params.get("band", 0.5),
                              tuple(self.params.get("temperature", (20, 30))))
            if self.params.get("exclude_training"):
                # clean-room test set: drop molecules in the measured data the rules were derived from
                train = set(pd.read_csv(self.cfg.path("exp_pka.tsv"), sep="\t", usecols=["inchikey"]).inchikey)
                mols = mols[~mols.inchikey.isin(train)]
            self._mols = mols
        return self._mols

    def score(self, spec: str, split: str) -> ScoreTable:
        m = select_split(self.molecules(), split).copy()
        pred = self.ctx.predict(spec, m.smiles)
        m["pred"] = m.smiles.map(pred)
        m["pred_charge"] = m.pred.map(net_charge)
        m["value"] = (m.pred_charge == m.charge).astype(float)
        return ScoreTable(self.name, m.assign(unit=m.inchikey, cluster=m.inchikey, weight=1.0))

    def summary(self, table: ScoreTable) -> dict:
        f = table.frame
        charged = f[f.charge != 0]
        return {"n": len(f), "charged_n": len(charged),
                "charged": float(charged.value.mean()) if len(charged) else float("nan")}
