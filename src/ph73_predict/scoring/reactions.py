"""Reaction-based scorers.

``reaction_invariance``: an ionisable group that a reaction leaves untouched
should carry the same predicted charge on both sides. Each participant is
predicted on its own, then group charges are compared through the atom map.
Groups within ``min_distance_bonds`` of the reaction centre are skipped, since
a nearby reaction centre can genuinely shift a pKa. No ChemAxon input: the
predictor is only compared with itself. Bootstrap clusters are reactions.

``reaction_breakage``: the cost of adopting a prediction. For each participant
of a balanced, fully defined Rhea reaction, if its prediction differs in charge
or H count from the participant Rhea uses now, every reaction it takes part in
(with a non-zero net coefficient) would stop balancing, because the curated H+
coefficient stays as it is. Each molecule is weighted by its number of
reactions; the value is 1 - (reactions broken / reactions involved). This
weights disagreements with Rhea's current (ChemAxon-derived) participants by
how much curation they would trigger; it does not say who is right.
"""

import json
from collections import Counter

import pandas as pd
from rdkit import Chem

from ph73_predict.data import split3
from ph73_predict.reactions import PROTON, composition, load_atom_maps, load_participants, load_reactions
from ph73_predict.scoring.base import Scorer, ScoreTable, select_split


def _skeleton(mol: Chem.Mol) -> Chem.Mol:
    m = Chem.RWMol(mol)
    for a in m.GetAtoms():
        a.SetFormalCharge(0)
        a.SetIsAromatic(False)
        a.SetNumExplicitHs(0)
        a.SetNoImplicit(True)
        a.SetAtomMapNum(0)
        a.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
    for b in m.GetBonds():
        b.SetBondType(Chem.BondType.SINGLE)
        b.SetIsAromatic(False)
    m.UpdatePropertyCache(strict=False)
    Chem.FastFindRings(m)
    return m


def atom_charges(mol: Chem.Mol, predicted: str):
    """Formal charge of each atom of ``mol`` in the predicted structure, matched
    on the heavy-atom graph; None if the prediction is not the same graph.

    >>> atom_charges(Chem.MolFromSmiles("OC(=O)CN"), "[NH3+]CC(=O)[O-]")
    [0, 0, -1, 0, 1]
    """
    p = Chem.MolFromSmiles(predicted) if predicted else None
    if p is None or p.GetNumAtoms() != mol.GetNumAtoms():
        return None
    match = _skeleton(mol).GetSubstructMatch(_skeleton(p))
    if not match:
        return None
    out = [0] * mol.GetNumAtoms()
    for i, j in enumerate(match):
        out[j] = p.GetAtomWithIdx(i).GetFormalCharge()
    return out


class ReactionInvarianceScorer(Scorer):
    name = "reaction_invariance"
    label = "untouched groups keep their charge across Rhea reactions"
    independent_of_chemaxon = True

    def _load(self):
        if hasattr(self, "_pairs"):
            return
        pairs = pd.read_csv(self.cfg.path("group_pairs.tsv"), sep="\t", dtype=str, keep_default_na=False)
        pairs["distance"] = pairs.distance.astype(int)
        cut = int(self.params.get("min_distance_bonds", 3))
        self._pairs = pairs[(pairs.distance > cut) | (pairs.distance < 0)].copy()
        maps = load_atom_maps(self.cfg).set_index("master")
        comps = {}
        for master in self._pairs.master.unique():
            for side, part in enumerate(maps.mapped_rxn[master].split(">>")):
                for ci, smi in enumerate(part.split(".")):
                    m = Chem.MolFromSmiles(smi)
                    for a in m.GetAtoms():
                        a.SetAtomMapNum(0)
                    comps[(master, side, ci)] = m
        self._comps = comps
        self._comp_smiles = {k: Chem.MolToSmiles(m) for k, m in comps.items()}

    def score(self, spec: str, split: str) -> ScoreTable:
        self._load()
        p = select_split(self._pairs, split).copy()
        keys = {(m, 0, int(c)) for m, c in zip(p.master, p.left_comp)}
        keys |= {(m, 1, int(c)) for m, c in zip(p.master, p.right_comp)}
        pred = self.ctx.predict(spec, (self._comp_smiles[k] for k in keys))
        charges = {k: atom_charges(self._comps[k], pred[self._comp_smiles[k]]) for k in keys}

        def group_charge(key, atoms):
            q = charges[key]
            return None if q is None else sum(q[i] for i in json.loads(atoms))

        p["left_q"] = [group_charge((m, 0, int(c)), a) for m, c, a in zip(p.master, p.left_comp, p.left_atoms)]
        p["right_q"] = [group_charge((m, 1, int(c)), a) for m, c, a in zip(p.master, p.right_comp, p.right_atoms)]
        p["value"] = [float(lq is not None and lq == rq) for lq, rq in zip(p.left_q, p.right_q)]
        unit = p.master + ":" + p.left_comp + ":" + p.left_atoms
        return ScoreTable(self.name, p.assign(unit=unit, cluster=p.master, weight=1.0))

    def summary(self, table: ScoreTable) -> dict:
        f = table.frame
        return {"n": len(f), "reactions": int(f.master.nunique()),
                "inconsistent_reactions": int(f[f.value == 0].master.nunique())}


def molecule_split(chebi: str) -> str:
    return split3(chebi, "molecule:")


class ReactionBreakageScorer(Scorer):
    name = "reaction_breakage"
    label = "cost of adoption: Rhea reactions kept balanced"
    independent_of_chemaxon = False

    def _load(self):
        if hasattr(self, "_mols"):
            return
        r = load_reactions(self.cfg)
        ok = set(r[r.balanced & ~r.generic].master)
        parts = load_participants(self.cfg)
        parts = parts[parts.master.isin(ok) & (parts.chebi != PROTON)]
        coef = Counter()
        for master, side, chebi in zip(parts.master, parts.side, parts.chebi):
            coef[(master, chebi)] += 1 if side == 1 else -1
        self._coef = {k: v for k, v in coef.items() if v}
        n_rxn = Counter(chebi for _, chebi in self._coef)
        smiles = parts.drop_duplicates("chebi").set_index("chebi").smiles
        m = pd.DataFrame({"chebi": list(n_rxn), "n_rxn": list(n_rxn.values())})
        m["smiles"] = m.chebi.map(smiles)
        m["split"] = m.chebi.map(molecule_split)
        self._mols = m

    def score(self, spec: str, split: str) -> ScoreTable:
        self._load()
        m = select_split(self._mols, split).copy()
        pred = self.ctx.predict(spec, m.smiles)
        cur = {s: composition(Chem.MolFromSmiles(s))[:2] for s in m.smiles}
        new = {s: composition(Chem.MolFromSmiles(p))[:2] if p else None for s, p in pred.items() if s in cur}
        m["pred"] = m.smiles.map(pred)
        m["delta_charge"] = [new[s][0] - cur[s][0] if new[s] else None for s in m.smiles]
        m["delta_h"] = [new[s][1] - cur[s][1] if new[s] else None for s in m.smiles]
        m["breaks"] = [new[s] != cur[s] for s in m.smiles]
        m["n_break"] = m.n_rxn.where(m.breaks, 0)
        m["value"] = (~m.breaks).astype(float)
        return ScoreTable(self.name, m.assign(unit=m.chebi, cluster=m.chebi, weight=m.n_rxn.astype(float)))

    def joint_breaks(self, table: ScoreTable) -> int:
        """Reactions unbalanced when all predictions in ``table`` are adopted together."""
        dq = {c: (q, h) for c, q, h, b in zip(table.frame.chebi, table.frame.delta_charge,
                                               table.frame.delta_h, table.frame.breaks) if b}
        net = Counter()
        broken = set()
        for (master, chebi), c in self._coef.items():
            if chebi in dq:
                q, h = dq[chebi]
                if pd.isna(q):  # prediction failed: treat as unbalanced
                    broken.add(master)
                    continue
                net[(master, "q")] += c * q
                net[(master, "h")] += c * h
        broken |= {master for (master, _), v in net.items() if v}
        return len(broken)

    def summary(self, table: ScoreTable) -> dict:
        f = table.frame
        return {"molecules": len(f), "molecules_changed": int(f.breaks.sum()),
                "reaction_participations": int(f.n_rxn.sum()), "broken_participations": int(f.n_break.sum()),
                "reactions_broken_jointly": self.joint_breaks(table)}


class ProtonReleaseScorer(Scorer):
    """Stub: measured proton release per reaction.

    No machine-readable source of measured proton release for Rhea reactions
    that is independent of ChemAxon was found (see README). Give a TSV with
    columns ``master`` (Rhea master ID) and ``delta_h`` (protons released per
    reaction at the configured pH) as ``params.path`` to use it. The predicted
    release is the H+ coefficient that balances H once every participant is
    replaced by its prediction.
    """

    name = "proton_release"
    label = "measured proton release (stub; no independent source)"
    independent_of_chemaxon = True

    def score(self, spec: str, split: str) -> ScoreTable:
        path = self.params.get("path")
        if not path:
            raise ValueError("proton_release needs params.path: a TSV with master and delta_h columns")
        obs = pd.read_csv(path, sep="\t", dtype={"master": str})
        obs["split"] = obs.master.map(lambda x: split3(x, "reaction:"))
        obs = select_split(obs, split).copy()
        parts = load_participants(self.cfg)
        parts = parts[parts.master.isin(set(obs.master)) & (parts.chebi != PROTON)]
        pred = self.ctx.predict(spec, parts.smiles)
        release = Counter()
        for master, side, s in zip(parts.master, parts.side, parts.smiles):
            p = pred.get(s)
            h = composition(Chem.MolFromSmiles(p))[1] if p else float("nan")
            release[master] += h if side == 0 else -h
        obs["predicted"] = obs.master.map(release)
        obs["value"] = ((obs.predicted - obs.delta_h).abs() < 0.5).astype(float)
        return ScoreTable(self.name, obs.assign(unit=obs.master, cluster=obs.master, weight=1.0))
