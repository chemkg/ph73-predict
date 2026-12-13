"""Package the benchmark and predictions as Parquet for Zenodo, and upload them.

The bundle holds the Rhea benchmark with each predictor's calls, the per-molecule
reaction-breakage table, the RXNMapper atom maps, the ChEBI structures and the
exact Rhea mapping file used. IUPAC-derived data is left out (CC BY-NC 4.0).
"""

import gzip
import hashlib
import json
import os
import shutil
import subprocess
import tarfile
from importlib import resources
from pathlib import Path

import pandas as pd

from ph73_predict.config import Config
from ph73_predict.data import chebi_smiles, rhea_release

RESOURCES = resources.files("ph73_predict") / "resources"


def make_bundle(cfg: Config, version: str, rhea_tables: dict, breakage: pd.DataFrame) -> Path:
    """``rhea_tables``: predictor label -> Rhea-mapping ScoreTable frame scored on all rows."""
    out = cfg.path("release", f"ph73-{version}")
    out.mkdir(parents=True, exist_ok=True)
    first = next(iter(rhea_tables.values()))
    bench = pd.DataFrame({
        "chebi_id": "CHEBI:" + first.src, "chebi_name": first.src_name,
        "rhea_ph7_3_id": "CHEBI:" + first.tgt, "rhea_ph7_3_name": first.tgt_name,
        "rhea_origin": first.origin, "split": first.split, "changed": ~first.identity,
        "smiles": first.src_can, "rhea_ph7_3_smiles": first.tgt_can,
    })
    for label, t in rhea_tables.items():
        t = t.set_index("unit").reindex(first.unit)
        bench[f"pred_{label}_smiles"] = t.pred.to_numpy()
        bench[f"pred_{label}_id"] = ("CHEBI:" + t.pred_id).to_numpy()
        bench[f"{label}_matches_rhea_id"] = (t.value == 1).to_numpy()
    bench.to_parquet(out / "benchmark.parquet", index=False, compression="zstd")
    breakage.to_parquet(out / "reaction_breakage.parquet", index=False, compression="zstd")
    pd.read_csv(cfg.path("atom_maps.tsv"), sep="\t", dtype=str).to_parquet(
        out / "rhea_atom_maps.parquet", index=False, compression="zstd")
    s = chebi_smiles(cfg)
    s.assign(chebi_id="CHEBI:" + s.compound_id)[["chebi_id", "name", "smiles"]].to_parquet(
        out / "chebi_structures.parquet", index=False, compression="zstd")
    with cfg.path("rhea", "chebi_pH7_3_mapping.tsv").open("rb") as f, gzip.open(out / "rhea_chebi_pH7_3_mapping.tsv.gz", "wb") as g:
        shutil.copyfileobj(f, g)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    card = (RESOURCES / "datacard.md").read_text().format(
        version=version, commit=commit, rhea_release=rhea_release(cfg), benchmark=len(bench),
        changed=int(bench.changed.sum()), chebi_structures=len(s), breakage=len(breakage),
        predictors=", ".join(rhea_tables))
    (out / "DATACARD.md").write_text(card)
    files = sorted(p.name for p in out.iterdir() if p.name != "SHA256SUMS")
    (out / "SHA256SUMS").write_text("".join(
        f"{hashlib.sha256((out / f).read_bytes()).hexdigest()}  {f}\n" for f in files))
    with tarfile.open(f"{out}.tar", "w") as t:
        t.add(out, arcname=out.name)
    return out


def zenodo_upload(bundle: Path, token: str, sandbox: bool = False, new_version_of: int = None,
                  draft: int = None, publish: bool = False) -> dict:
    """Upload a bundle as a Zenodo draft (published only with ``publish``)."""
    import datetime

    import httpx

    base = "https://sandbox.zenodo.org/api" if sandbox else "https://zenodo.org/api"
    files = sorted(f for f in os.listdir(bundle) if (bundle / f).is_file())
    if "SHA256SUMS" not in files or "DATACARD.md" not in files:
        raise ValueError(f"{bundle} is not a bundle written by `ph73-predict bundle`")
    with httpx.Client(headers={"Authorization": f"Bearer {token}"},
                      timeout=httpx.Timeout(60, read=None, write=None)) as client:
        if draft:
            dep = client.get(f"{base}/deposit/depositions/{draft}").raise_for_status().json()
            if dep["submitted"]:
                raise ValueError(f"deposition {draft} is already published")
            done = {f["filename"] for f in dep.get("files", [])}
            files = [f for f in files if f not in done]
        elif new_version_of:
            r = client.post(f"{base}/deposit/depositions/{new_version_of}/actions/newversion").raise_for_status()
            dep = client.get(r.json()["links"]["latest_draft"]).raise_for_status().json()
            for f in dep.get("files", []):  # carried over from the previous version
                client.delete(f"{base}/deposit/depositions/{dep['id']}/files/{f['id']}").raise_for_status()
        else:
            dep = client.post(f"{base}/deposit/depositions", json={}).raise_for_status().json()
        for f in files:
            with (bundle / f).open("rb") as fh:
                client.put(f"{dep['links']['bucket']}/{f}", content=fh).raise_for_status()
        meta = json.loads((RESOURCES / "zenodo_metadata.json").read_text())
        meta["metadata"].setdefault("publication_date", datetime.date.today().isoformat())
        client.put(f"{base}/deposit/depositions/{dep['id']}", json=meta).raise_for_status()
        if publish:
            client.post(f"{base}/deposit/depositions/{dep['id']}/actions/publish").raise_for_status()
        return client.get(f"{base}/deposit/depositions/{dep['id']}").raise_for_status().json()
