"""Rhea reactions: parsing, balance, atom mapping, reaction centres.

One reaction per Rhea master ID, read from its left-to-right RXN file.
Stoichiometric coefficients are given in RXN files by repeating a molecule.

Atom maps come from the RXN file when Rhea provides them (``source=rhea``);
otherwise from RXNMapper (``source=rxnmapper``, needs the ``mapping`` extra).
Rhea release 143 ships no atom maps in its RXN files, so in practice they all
come from RXNMapper, the same model Rhea uses for its website's atom-map view.

>>> composition(Chem.MolFromSmiles("CC(=O)[O-]"))
(-1, 3, (('C', 2), ('O', 2)))
>>> composition(Chem.MolFromSmiles("[H+]"))
(1, 1, ())
"""

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pandas as pd
from rdkit import Chem, RDLogger

from ph73_predict.config import Config
from ph73_predict.data import split3
from ph73_predict.groups import ionisable_groups

RDLogger.DisableLog("rdApp.*")

PROTON = "15378"  # CHEBI:15378, hydron
MAX_TOKENS = 512  # RXNMapper's limit


def reaction_split(master: str) -> str:
    """Split of a reaction (by Rhea master ID).

    >>> reaction_split("13065")
    'dev'
    """
    return split3(master, "reaction:")


def composition(mol: Chem.Mol) -> tuple:
    """(net charge, H count, heavy-atom formula) of a molecule."""
    heavy = Counter()
    h = 0
    for a in mol.GetAtoms():
        h += a.GetTotalNumHs()
        if a.GetAtomicNum() == 1:
            h += 1
        else:
            heavy[a.GetSymbol()] += 1
    return Chem.GetFormalCharge(mol), h, tuple(sorted(heavy.items()))


def read_rxn(path: Path) -> list:
    """[(side, chebi_id, mol or None)] in file order; side 0 = left, 1 = right."""
    text = path.read_text()
    header, *blocks = text.split("$MOL\n")
    n_left = int(header.splitlines()[4].split()[0])
    out = []
    for i, block in enumerate(blocks):
        chebi = block.splitlines()[0].strip().removeprefix("CHEBI:")
        mol = Chem.MolFromMolBlock(block, sanitize=False, removeHs=False)
        if mol is not None and Chem.SanitizeMol(mol, catchErrors=True) != Chem.SanitizeFlags.SANITIZE_NONE:
            mol = None
        out.append((0 if i < n_left else 1, chebi, mol))
    return out


def _is_generic(mol: Optional[Chem.Mol]) -> bool:
    return mol is None or mol.GetNumAtoms() == 0 or any(a.GetAtomicNum() == 0 for a in mol.GetAtoms())


def _has_atom_maps(mol: Chem.Mol) -> bool:
    return any(a.GetAtomMapNum() for a in mol.GetAtoms())


def _smiles(mol: Chem.Mol, keep_maps: bool) -> str:
    m = Chem.RemoveHs(mol, sanitize=False) if mol.GetNumAtoms() > 1 else Chem.Mol(mol)
    if not keep_maps:
        for a in m.GetAtoms():
            a.SetAtomMapNum(0)
    return Chem.MolToSmiles(m, canonical=not keep_maps)


def build_reactions(cfg: Config) -> pd.DataFrame:
    """Write ``reactions.tsv`` (one row per Rhea master reaction) and
    ``participants.tsv`` (one row per participant occurrence)."""
    directions = pd.read_csv(cfg.path("rhea", "rhea-directions.tsv"), sep="\t", dtype=str)
    rows, parts = [], []
    for master, lr in zip(directions.RHEA_ID_MASTER, directions.RHEA_ID_LR):
        path = cfg.path("rhea", "rxn", f"{lr}.rxn")
        if not path.exists():
            continue
        comps = read_rxn(path)
        generic = any(_is_generic(m) for _, _, m in comps)
        balanced = False
        if not generic:
            sides = [[composition(m) for s, _, m in comps if s == side] for side in (0, 1)]
            totals = [(sum(c[0] for c in s), sum(c[1] for c in s),
                       sum((Counter(dict(c[2])) for c in s), Counter())) for s in sides]
            balanced = totals[0] == totals[1]
        heavy = [m for _, _, m in comps if not generic and m.GetNumHeavyAtoms()]
        rhea_mapped = bool(heavy) and all(_has_atom_maps(m) for m in heavy)
        rows.append(dict(master=master, lr=lr, generic=generic, balanced=balanced, rhea_mapped=rhea_mapped,
                         split=reaction_split(master),
                         mapped_rxn=_reaction_smiles(comps, keep_maps=True) if rhea_mapped else ""))
        for pos, (side, chebi, mol) in enumerate(comps):
            parts.append(dict(master=master, pos=pos, side=side, chebi=chebi,
                              smiles="" if _is_generic(mol) else _smiles(mol, keep_maps=False)))
    r = pd.DataFrame(rows)
    r.to_csv(cfg.path("reactions.tsv"), sep="\t", index=False)
    pd.DataFrame(parts).to_csv(cfg.path("participants.tsv"), sep="\t", index=False)
    print(f"{len(r)} reactions: {(~r.generic).sum()} with defined structures, {r.balanced.sum()} balanced, "
          f"{r.rhea_mapped.sum()} with a Rhea atom map")
    return r


def _reaction_smiles(comps: list, keep_maps: bool) -> str:
    """Reaction SMILES for mapping, in RXN order; protons (no heavy atoms) are left out."""
    sides = [[_smiles(m, keep_maps) for s, c, m in comps if s == side and m.GetNumHeavyAtoms()] for side in (0, 1)]
    return ".".join(sides[0]) + ">>" + ".".join(sides[1])


def load_reactions(cfg: Config) -> pd.DataFrame:
    r = pd.read_csv(cfg.path("reactions.tsv"), sep="\t", dtype=str, keep_default_na=False)
    for col in ("generic", "balanced", "rhea_mapped"):
        r[col] = r[col] == "True"
    return r


def load_participants(cfg: Config) -> pd.DataFrame:
    p = pd.read_csv(cfg.path("participants.tsv"), sep="\t", dtype=str, keep_default_na=False)
    p["side"] = p.side.astype(int)
    p["pos"] = p.pos.astype(int)
    return p


def map_reactions(cfg: Config, batch_size: int = 16, limit: Optional[int] = None) -> pd.DataFrame:
    """Write ``atom_maps.tsv``: a mapped reaction SMILES per reaction (Rhea's, else RXNMapper's).

    Components are kept in RXN order (protons dropped); ``chebi`` lists their
    ChEBI IDs as ``left,...>>right,...``. Reactions over RXNMapper's 512-token
    limit are recorded with ``source=too_long``.
    """
    from rxnmapper import RXNMapper

    r = load_reactions(cfg)
    r = r[~r.generic]
    if limit:
        r = r.head(limit)
    parts = load_participants(cfg)
    parts = parts[parts.master.isin(set(r.master))]
    parts = parts[[Chem.MolFromSmiles(x).GetNumHeavyAtoms() > 0 for x in parts.smiles]]
    chebi = {m: ",".join(g[g.side == 0].chebi) + ">>" + ",".join(g[g.side == 1].chebi)
             for m, g in parts.sort_values("pos").groupby("master")}
    smiles = {m: ".".join(g[g.side == 0].smiles) + ">>" + ".".join(g[g.side == 1].smiles)
              for m, g in parts.sort_values("pos").groupby("master")}
    out = [dict(master=m, source="rhea", confidence="", chebi=chebi[m], mapped_rxn=x)
           for m, x in zip(r.master, r.mapped_rxn) if x]
    todo = [m for m, x in zip(r.master, r.mapped_rxn) if not x and m in smiles]
    mapper = RXNMapper()
    fits = [m for m in todo if len(mapper.tokenize_for_model(smiles[m])) <= MAX_TOKENS]
    out += [dict(master=m, source="too_long", confidence="", chebi=chebi[m], mapped_rxn="")
            for m in sorted(set(todo) - set(fits))]
    for i in range(0, len(fits), batch_size):
        batch = fits[i:i + batch_size]
        for m, res in zip(batch, mapper.get_attention_guided_atom_maps([smiles[x] for x in batch],
                                                                       canonicalize_rxns=False)):
            out.append(dict(master=m, source="rxnmapper", confidence=f"{res['confidence']:.4f}",
                            chebi=chebi[m], mapped_rxn=res["mapped_rxn"]))
        if i % (batch_size * 100) == 0:
            print(f"  mapped {i + len(batch)}/{len(fits)}")
    d = pd.DataFrame(out)
    d.to_csv(cfg.path("atom_maps.tsv"), sep="\t", index=False)
    print(d.source.value_counts().to_string())
    return d


def load_atom_maps(cfg: Config) -> pd.DataFrame:
    return pd.read_csv(cfg.path("atom_maps.tsv"), sep="\t", dtype=str, keep_default_na=False)


# ---------------------------------------------------------------- reaction centres


@dataclass(frozen=True)
class GroupPair:
    """An ionisable group on the left and its image on the right of a reaction."""

    master: str
    left_comp: int
    left_atoms: tuple
    right_comp: int
    right_atoms: tuple
    distance: int  # bonds from the group to the nearest reaction-centre atom (-1: none in that molecule)


def _neutral(mol: Chem.Mol) -> Chem.Mol:
    from rdkit.Chem.MolStandardize import rdMolStandardize

    m = rdMolStandardize.Uncharger().uncharge(mol)
    assert m.GetNumAtoms() == mol.GetNumAtoms()
    return m


def group_pairs(mapped_rxn: str, master: str) -> list:
    """Pairs of matching ionisable groups across an atom-mapped reaction.

    The reaction centre is every mapped atom whose mapped heavy-atom neighbours
    change, or whose H count changes once both sides are neutralised. An
    ionisable group's H count is summed over the group, so the choice of which
    carboxylate O carries the H is not a change. A group is paired only if all
    its atoms are mapped onto one ionisable group on the other side and none of
    them is in the centre.

    ATP hydrolysis: the four basic N of adenine are 7-9 bonds from the centre
    (the terminal P-O bond) and are paired. The triphosphate is one merged
    group (its P-O-P oxygens are shared) that contains the centre, so it is not.

    >>> rxn = ("[NH2:1][c:2]1[n:3][cH:4][n:5][c:6]2[c:7]1[n:8][cH:9][n:10]2[C@@H:11]1[O:12][C@H:13]"
    ...        "([CH2:14][O:15][P:16](=[O:17])([O-:18])[O:19][P:20](=[O:21])([O-:22])[O:23][P:29](=[O:30])"
    ...        "([O-:31])[O-:32])[C@@H:24]([OH:25])[C@H:26]1[OH:27].[OH2:28]>>[NH2:1][c:2]1[n:3][cH:4][n:5]"
    ...        "[c:6]2[c:7]1[n:8][cH:9][n:10]2[C@@H:11]1[O:12][C@H:13]([CH2:14][O:15][P:16](=[O:17])([O-:18])"
    ...        "[O:19][P:20](=[O:21])([O-:22])[O-:23])[C@@H:24]([OH:25])[C@H:26]1[OH:27].[OH:28][P:29](=[O:30])"
    ...        "([O-:31])[O-:32]")
    >>> [(len(p.left_atoms), p.distance) for p in group_pairs(rxn, "13065")]
    [(1, 9), (1, 9), (1, 7), (1, 7)]
    """
    left, right = (s.split(".") for s in mapped_rxn.split(">>"))
    lmols = [Chem.MolFromSmiles(s) for s in left]
    rmols = [Chem.MolFromSmiles(s) for s in right]
    where = [{}, {}]  # map number -> (component, atom index)
    for side, mols in enumerate((lmols, rmols)):
        for ci, m in enumerate(mols):
            for a in m.GetAtoms():
                if a.GetAtomMapNum():
                    where[side][a.GetAtomMapNum()] = (ci, a.GetIdx())
    lneu, rneu = [_neutral(m) for m in lmols], [_neutral(m) for m in rmols]
    lgroups = [ionisable_groups(m) for m in lneu]
    rgroups = [ionisable_groups(m) for m in rneu]

    def unit_of(groups, ci, idx):
        return next((g for g in groups[ci] if idx in g), frozenset([idx]))

    def neighbours(mols, ci, idx):
        return Counter(n.GetAtomMapNum() for n in mols[ci].GetAtomWithIdx(idx).GetNeighbors()
                       if n.GetAtomicNum() > 1)

    def unit_h(neu, ci, unit):
        return sum(neu[ci].GetAtomWithIdx(i).GetTotalNumHs() for i in unit)

    centre = set()  # left (component, atom)
    for mapnum, (lc, li) in where[0].items():
        if mapnum not in where[1]:
            centre.add((lc, li))
            continue
        rc, ri = where[1][mapnum]
        if neighbours(lmols, lc, li) != neighbours(rmols, rc, ri) or 0 in neighbours(lmols, lc, li):
            centre.add((lc, li))
            continue
        lu, ru = unit_of(lgroups, lc, li), unit_of(rgroups, rc, ri)
        if unit_h(lneu, lc, lu) != unit_h(rneu, rc, ru):
            centre.add((lc, li))
    # unmapped left atoms (leaving groups) are centre atoms too
    for ci, m in enumerate(lmols):
        centre.update((ci, a.GetIdx()) for a in m.GetAtoms() if not a.GetAtomMapNum() and a.GetAtomicNum() > 1)

    pairs = []
    for lc, groups in enumerate(lgroups):
        dist = Chem.GetDistanceMatrix(lmols[lc])
        centre_here = [i for c, i in centre if c == lc]
        for g in groups:
            if any((lc, i) in centre for i in g):
                continue
            maps = [lmols[lc].GetAtomWithIdx(i).GetAtomMapNum() for i in g]
            if not all(maps) or not all(m in where[1] for m in maps):
                continue
            images = {where[1][m] for m in maps}
            if len({c for c, _ in images}) != 1:
                continue
            rc = next(iter(images))[0]
            image = frozenset(i for _, i in images)
            if image not in rgroups[rc]:
                continue
            d = int(min(dist[i][j] for i in g for j in centre_here)) if centre_here else -1
            pairs.append(GroupPair(master, lc, tuple(sorted(g)), rc, tuple(sorted(image)), d))
    return pairs


def build_group_pairs(cfg: Config) -> pd.DataFrame:
    """Write ``group_pairs.tsv`` from ``atom_maps.tsv`` (predictor independent)."""
    maps = load_atom_maps(cfg)
    maps = maps[maps.mapped_rxn != ""]
    rows = []
    for master, rxn, chebi in zip(maps.master, maps.mapped_rxn, maps.chebi):
        lch, rch = (s.split(",") for s in chebi.split(">>"))
        for p in group_pairs(rxn, master):
            rows.append(dict(master=master, split=reaction_split(master),
                             left_comp=p.left_comp, left_chebi=lch[p.left_comp], left_atoms=json.dumps(p.left_atoms),
                             right_comp=p.right_comp, right_chebi=rch[p.right_comp],
                             right_atoms=json.dumps(p.right_atoms), distance=p.distance))
    d = pd.DataFrame(rows)
    d.to_csv(cfg.path("group_pairs.tsv"), sep="\t", index=False)
    print(f"{len(d)} group pairs in {d.master.nunique()} reactions")
    return d
