"""Rule audits: how a SMARTS group is treated by Rhea, and what measured pKa says.

``rhea_audit`` tallies the charge Rhea gives atom ``:1`` of a SMARTS (matched
on the neutralised target) over *train* targets whose protonation group has
more than one ChEBI member. ``exp_audit`` reports the measured pKa of a group
from molecules where it is the only ionisable group, using the raw ChEMBL25 /
DataWarrior extracts of Baltruschat & Czodrowski (doi:10.5281/zenodo.7884512,
CC BY 4.0; their ChemAxon-filtered files are not used).
"""

import collections

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize

from ph73_predict.config import Config
from ph73_predict.data import load_bench
from ph73_predict.groups import sites
from ph73_predict.protonation import RuleSet


def _mapped_atom(pattern: Chem.Mol) -> int:
    return next((a.GetIdx() for a in pattern.GetAtoms() if a.GetAtomMapNum() == 1), 0)


def rhea_audit(cfg: Config, smarts_list: list) -> list:
    u = rdMolStandardize.Uncharger()
    b = load_bench(cfg)
    b = b[b.split == "train"]
    b = b[b.tgt.map(b.tgt.value_counts()) >= 2].drop_duplicates("tgt")
    mols = [(t, n, Chem.MolFromSmiles(s)) for t, n, s in zip(b.tgt, b.tgt_name, b.tgt_can)]
    mols = [(t, n, m, u.uncharge(m)) for t, n, m in mols if m is not None]
    out = [f"reliable train targets: {len(mols)}"]
    for sma in smarts_list:
        p = Chem.MolFromSmarts(sma)
        mi = _mapped_atom(p)
        count, examples = collections.Counter(), collections.defaultdict(list)
        for t, n, m, neutral in mols:
            seen = set()
            for mt in neutral.GetSubstructMatches(p, uniquify=False):
                if mt[mi] in seen:
                    continue
                seen.add(mt[mi])
                q = m.GetAtomWithIdx(mt[mi]).GetFormalCharge()
                count[q] += 1
                if len(examples[q]) < 3:
                    examples[q].append(f"{t}:{n[:40]}")
        out.append(f"{sma}\n   {dict(count)}  ex: {dict(examples)}")
    return out


def build_exp_pka(cfg: Config) -> pd.DataFrame:
    """Write ``exp_pka.tsv`` from the two RAW extracts (needs ``fetch --exp-pka``)."""
    u = rdMolStandardize.Uncharger()
    rows = []
    for name in ("chembl25", "datawarrior"):
        for m in Chem.SDMolSupplier(str(cfg.path("mlpka", "datasets", f"{name}.sdf"))):
            if m is None or not m.HasProp("pKa"):
                continue
            pka = pd.to_numeric(m.GetProp("pKa"), errors="coerce")
            if pd.isna(pka):
                continue
            kind = m.GetProp("basicOrAcidic").strip().lower() if m.HasProp("basicOrAcidic") else ""
            m = u.uncharge(Chem.RemoveHs(m))
            if Chem.GetFormalCharge(m) != 0 or len(Chem.GetMolFrags(m)) > 1:
                continue
            rows.append(dict(source=name, smiles=Chem.MolToSmiles(m), inchikey=Chem.MolToInchiKey(m),
                             pka=float(pka), kind={"acidic": "acid", "basic": "base"}.get(kind, "")))
    d = pd.DataFrame(rows)
    d.to_csv(cfg.path("exp_pka.tsv"), sep="\t", index=False)
    return d


def load_single_site(cfg: Config) -> pd.DataFrame:
    """Measured molecules with exactly one ionisable group."""
    d = pd.read_csv(cfg.path("exp_pka.tsv"), sep="\t", dtype={"kind": str}, keep_default_na=False)
    d["mol"] = [Chem.MolFromSmiles(s) for s in d.smiles]
    d = d[d.mol.notna()].copy()
    d["sites"] = [sites(m) for m in d.mol]
    return d[[len(s) == 1 for s in d.sites]]


def exp_audit(d: pd.DataFrame, smarts: str, ph: float = 7.3) -> str:
    p = Chem.MolFromSmarts(smarts)
    mi = _mapped_atom(p)
    hits = []
    for r in d.itertuples():
        (site, kind), = r.sites
        if any(mt[mi] == site for mt in r.mol.GetSubstructMatches(p)):
            if r.kind and r.kind != kind:
                continue  # the dataset says the value belongs to the other type
            hits.append((r.pka, kind, r.smiles))
    if not hits:
        return f"{smarts}\n   no single-site measurements"
    v = np.array([h[0] for h in hits])
    kind = hits[0][1]
    ion = (v < ph) if kind == "acid" else (v > ph)
    q = np.percentile(v, [10, 50, 90])
    ex = sorted(hits, key=lambda h: h[0])
    exs = ", ".join(f"{s} {x:.1f}" for x, _, s in (ex[:2] + ex[len(ex) // 2:len(ex) // 2 + 1] + ex[-2:]))[:300]
    return (f"{smarts}\n   n={len(v)} {kind}  median {q[1]:.2f} [p10 {q[0]:.2f}, p90 {q[2]:.2f}]  "
            f"ionized at {ph}: {ion.mean():.0%}\n   e.g. {exs}")


def rule_smarts(rules: RuleSet) -> list:
    """(label, SMARTS) for every rule of a rule set."""
    groups = [("ACID " + n, s) for n, s, _ in rules.acids]
    groups += [("AMINE (generic)", rules.amine)]
    groups += [("WEAK AMINE", s) for s in rules.weak_amines]
    groups += [("AMIDINE-type", s) for s in rules.amidines]
    groups += [(k, s) for k, s in (("CYCLIC DIKETONE", rules.cyclic_diketone), ("TROPOLONE", rules.tropolone),
                                   ("IMINO ACID", rules.imino_acid)) if s]
    return groups
