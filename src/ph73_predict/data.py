"""Download and prepare the benchmark data (all under ``data_dir``, gitignored).

Sources:

* Rhea (CC BY 4.0): ``chebi_pH7_3_mapping.tsv``, the RXN files and the ChEBI
  snapshot (``chebi.sdf.gz``) that is synchronised with the same Rhea release.
* IUPAC Digitized pKa Dataset (CC BY-NC 4.0; cloned, never redistributed).
* Optional: raw ChEMBL25/DataWarrior pKa extracts of Baltruschat & Czodrowski
  (CC BY 4.0), used by the clean-room rule audit.

Splits are fixed by hashing, so a molecule or reaction never changes split:

>>> rhea_split("16845"), rhea_split("57266")
('train', 'train')
>>> sorted({rhea_split(str(i)) for i in range(200)})
['dev', 'sealed', 'train']
"""

import csv
import gzip
import hashlib
import os
import pickle
import subprocess
import sys
import tarfile
import urllib.request
from multiprocessing import Pool

import pandas as pd
from rdkit import Chem, RDLogger

from ph73_predict.config import Config
from ph73_predict.predictors import canonical

RDLogger.DisableLog("rdApp.*")
csv.field_size_limit(sys.maxsize)

RHEA = "https://ftp.expasy.org/databases/rhea"
DOWNLOADS = {
    "rhea/chebi_pH7_3_mapping.tsv": f"{RHEA}/tsv/chebi_pH7_3_mapping.tsv",
    "rhea/rhea-directions.tsv": f"{RHEA}/tsv/rhea-directions.tsv",
    "rhea/rhea-rxn.tar.gz": f"{RHEA}/ctfiles/rhea-rxn.tar.gz",
    "rhea/chebi.sdf.gz": f"{RHEA}/ctfiles/chebi.sdf.gz",
    "rhea/rhea-release.properties": f"{RHEA}/rhea-release.properties",
}
IUPAC_REPO = "https://github.com/IUPAC/Dissociation-Constants"
EXP_PKA_REPO = "https://github.com/czodrowskilab/Machine-learning-meets-pKa"


def split3(key: str, salt: str) -> str:
    """train (80%) / dev (10%) / sealed (10%) by hash of ``salt + key``."""
    if int(hashlib.md5((salt + key).encode()).hexdigest(), 16) % 5:
        return "train"
    return "sealed" if int(hashlib.sha1(("sealed:" + salt + key).encode()).hexdigest(), 16) % 2 else "dev"


def rhea_split(tgt: str) -> str:
    """Split of a Rhea mapping row, by its target ChEBI ID (same as chemrof PR #102)."""
    return split3(tgt, "")


def fetch(cfg: Config, iupac: bool = True, exp_pka: bool = False, force: bool = False) -> None:
    for rel, url in DOWNLOADS.items():
        dest = cfg.path(rel)
        if dest.exists() and not force:
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {url}")
        urllib.request.urlretrieve(url, dest)
    rxn_dir = cfg.path("rhea", "rxn")
    if force or not rxn_dir.exists():
        with tarfile.open(cfg.path("rhea", "rhea-rxn.tar.gz")) as t:
            t.extractall(cfg.path("rhea"), filter="data")
    if iupac and not cfg.path("iupac").exists():
        subprocess.run(["git", "clone", "-q", "--depth", "1", IUPAC_REPO, str(cfg.path("iupac"))],
                       check=True, env={**os.environ, "GIT_LFS_SKIP_SMUDGE": "1"})
    if exp_pka and not cfg.path("mlpka").exists():
        subprocess.run(["git", "clone", "-q", "--depth", "1", EXP_PKA_REPO, str(cfg.path("mlpka"))], check=True)


def rhea_release(cfg: Config) -> str:
    props = dict(line.strip().split("=", 1) for line in cfg.path("rhea", "rhea-release.properties").open() if "=" in line)
    return f"{props['rhea.release.number']} ({props['rhea.release.date']})"


def prep_chebi(cfg: Config) -> pd.DataFrame:
    """Write ``chebi_smiles.tsv`` (one SMILES per ChEBI entry, from the molfile) and
    ``chebi_unparseable.tsv`` (entries whose molfile RDKit cannot sanitise)."""
    rows, bad = [], []
    with gzip.open(cfg.path("rhea", "chebi.sdf.gz"), "rb") as fh:
        for m in Chem.ForwardSDMolSupplier(fh, sanitize=False, removeHs=False):
            if m is None:
                continue
            cid = m.GetProp("ChEBI ID").removeprefix("CHEBI:")
            name = m.GetProp("ChEBI Name")
            if m.GetNumAtoms() == 0:
                continue
            problem = Chem.SanitizeMol(m, catchErrors=True)
            if problem != Chem.SanitizeFlags.SANITIZE_NONE:
                bad.append(dict(compound_id=cid, name=name, error=str(problem)))
                continue
            rows.append(dict(compound_id=cid, name=name, smiles=Chem.MolToSmiles(Chem.RemoveHs(m, sanitize=False))))
    s = pd.DataFrame(rows).drop_duplicates("compound_id")
    s.to_csv(cfg.path("chebi_smiles.tsv"), sep="\t", index=False)
    pd.DataFrame(bad).to_csv(cfg.path("chebi_unparseable.tsv"), sep="\t", index=False)
    print(f"{len(s)} ChEBI structures; {len(bad)} unparseable")
    return s


def chebi_smiles(cfg: Config) -> pd.DataFrame:
    return pd.read_csv(cfg.path("chebi_smiles.tsv"), sep="\t", dtype=str, keep_default_na=False)


def build_bench(cfg: Config) -> pd.DataFrame:
    """Write ``bench.tsv``: Rhea mapping rows with structures for both IDs, no R-groups."""
    s = chebi_smiles(cfg).set_index("compound_id")
    r = pd.read_csv(cfg.path("rhea", "chebi_pH7_3_mapping.tsv"), sep="\t", dtype=str)
    r.columns = ["src", "tgt", "origin"]
    r["src_name"], r["tgt_name"] = r.src.map(s.name), r.tgt.map(s.name)
    r["src_can"] = r.src.map(s.smiles).map(canonical)
    r["tgt_can"] = r.tgt.map(s.smiles).map(canonical)
    n0 = len(r)
    r = r.dropna(subset=["src_can", "tgt_can"])
    # polymers / R-groups / wildcard atoms cannot be protonated meaningfully
    r = r[~r.src_can.str.contains(r"\*") & ~r.tgt_can.str.contains(r"\*")].copy()
    r["split"] = r.tgt.map(rhea_split)
    r["identity"] = r.src == r.tgt
    r.to_csv(cfg.path("bench.tsv"), sep="\t", index=False)
    print(f"{n0} mapping rows; {len(r)} in the benchmark, {(~r.identity).sum()} changed")
    return r


def load_bench(cfg: Config) -> pd.DataFrame:
    b = pd.read_csv(cfg.path("bench.tsv"), sep="\t", dtype=str, keep_default_na=False)
    b["identity"] = b.identity == "True"
    return b


def chebi_index(cfg: Config) -> dict:
    """Canonical SMILES -> set of ChEBI IDs (cached as ``chebi_can_idx.pkl``)."""
    path = cfg.path("chebi_can_idx.pkl")
    if path.exists():
        return pickle.loads(path.read_bytes())
    s = chebi_smiles(cfg)
    with Pool(cfg.processes) as p:
        cans = p.map(canonical, s.smiles.tolist(), chunksize=500)
    idx: dict = {}
    for cid, c in zip(s.compound_id, cans):
        if c:
            idx.setdefault(c, set()).add(cid)
    path.write_bytes(pickle.dumps(idx))
    return idx


def prepare(cfg: Config) -> None:
    """Everything after ``fetch``: ChEBI SMILES, the Rhea benchmark, the index, reactions."""
    from ph73_predict import reactions

    prep_chebi(cfg)
    build_bench(cfg)
    if cfg.path("chebi_can_idx.pkl").exists():
        cfg.path("chebi_can_idx.pkl").unlink()
    print(f"{len(chebi_index(cfg))} distinct ChEBI structures indexed")
    reactions.build_reactions(cfg)
