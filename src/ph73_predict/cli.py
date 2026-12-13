"""ph73-predict: predict the major microspecies at pH 7.3 and score predictors.

Typical use::

    ph73-predict predict "NCC(O)=O"
    ph73-predict fetch && ph73-predict prepare && ph73-predict map-reactions
    ph73-predict score default --split dev
    ph73-predict benchmark --split dev
    ph73-predict hillclimb freeze   # then edit protonation.py
    ph73-predict hillclimb round
"""

import os
from pathlib import Path
from typing import List, Optional

import pandas as pd
import typer

from ph73_predict import data, hillclimb, reactions
from ph73_predict.config import DEFAULT_CONFIG, load_config
from ph73_predict.predictors import BUILTIN, canonical_prediction

app = typer.Typer(help=__doc__, no_args_is_help=True)
hc_app = typer.Typer(help="Hill-climbing: freeze the accepted rules, then compare edits against them.")
audit_app = typer.Typer(help="Check a SMARTS group against Rhea's conventions or measured pKa.")
app.add_typer(hc_app, name="hillclimb")
app.add_typer(audit_app, name="audit")

ConfigOpt = typer.Option(None, "--config", "-c", help="YAML config merged over the defaults")
SplitOpt = typer.Option("dev", "--split", "-s", help="train, dev, sealed or all")
UnsealOpt = typer.Option(False, "--unseal", help="allow the sealed split (logged)")
ScorerOpt = typer.Option(None, "--scorer", help="only these scorers (default: those enabled in the config)")

BASELINES = ["identity", "dimorphite", "original", "rhea_fitted", "default"]


@app.command()
def predict(smiles: List[str], predictor: str = typer.Option("default", "--predictor", "-p")):
    """Print the predicted pH 7.3 major microspecies of each SMILES."""
    for s in smiles:
        typer.echo(f"{s}\t{canonical_prediction(predictor, s)}")


@app.command()
def predictors():
    """List the built-in predictors."""
    for name, desc in BUILTIN.items():
        typer.echo(f"{name:12s} {desc}")


@app.command("show-config")
def show_config():
    """Print the default configuration (copy it to make your own)."""
    typer.echo(DEFAULT_CONFIG.read_text())


@app.command()
def fetch(config: Optional[Path] = ConfigOpt,
          iupac: bool = typer.Option(True, help="clone the IUPAC pKa dataset (CC BY-NC)"),
          exp_pka: bool = typer.Option(False, help="clone the raw ChEMBL/DataWarrior pKa extracts"),
          force: bool = False):
    """Download Rhea, the Rhea-synchronised ChEBI snapshot and the pKa data."""
    data.fetch(load_config(config), iupac=iupac, exp_pka=exp_pka, force=force)


@app.command()
def prepare(config: Optional[Path] = ConfigOpt):
    """Build ChEBI SMILES, the Rhea benchmark, the structure index and the reaction tables."""
    data.prepare(load_config(config))


@app.command("map-reactions")
def map_reactions(config: Optional[Path] = ConfigOpt, batch_size: int = 16, limit: Optional[int] = None):
    """Atom-map Rhea reactions (Rhea's map, else RXNMapper) and find untouched group pairs."""
    cfg = load_config(config)
    reactions.map_reactions(cfg, batch_size=batch_size, limit=limit)
    reactions.build_group_pairs(cfg)


def _objective(config, scorer):
    from ph73_predict.scoring import Objective

    return Objective(load_config(config), scorer or None)


def _print_rows(rows: list) -> None:
    for r in rows:
        extra = {k: v for k, v in r.items()
                 if k not in ("predictor", "scorer", "weight", "score", "lo", "hi", "independent_of_chemaxon")}
        ci = f"[{r['lo']:.4f}, {r['hi']:.4f}]" if "lo" in r else ""
        flag = "" if r.get("independent_of_chemaxon", True) else "  (ChemAxon-derived)"
        typer.echo(f"  {r['scorer']:20s} w={r['weight']:<5g} {r['score']:.4f} {ci:20s} {extra}{flag}")


@app.command()
def score(predictor: str = typer.Argument("default", help="built-in name, rules file (.py) or module:function"),
          config: Optional[Path] = ConfigOpt, split: str = SplitOpt, unseal: bool = UnsealOpt,
          scorer: Optional[List[str]] = ScorerOpt,
          details: Optional[Path] = typer.Option(None, help="directory for per-unit score tables")):
    """Score one predictor: every component separately, then the combined objective."""
    obj = _objective(config, scorer)
    split = obj.check_split(split, unseal)
    tables = obj.evaluate(predictor, split)
    typer.echo(f"{predictor} on {split}")
    _print_rows(obj.report(predictor, tables))
    if details:
        details.mkdir(parents=True, exist_ok=True)
        for n, t in tables.items():
            t.frame.to_csv(details / f"{n}.tsv", sep="\t", index=False)


@app.command()
def benchmark(predictors: Optional[List[str]] = typer.Argument(None, help=f"default: {' '.join(BASELINES)}"),
              config: Optional[Path] = ConfigOpt, split: str = SplitOpt, unseal: bool = UnsealOpt,
              scorer: Optional[List[str]] = ScorerOpt,
              out: Optional[Path] = typer.Option(None, help="write the table as TSV")):
    """Score several predictors with every scorer; one row per predictor x component."""
    obj = _objective(config, scorer)
    split = obj.check_split(split, unseal)
    rows = []
    for p in predictors or BASELINES:
        tables = obj.evaluate(p, split)
        r = obj.report(p, tables)
        typer.echo(f"{p} on {split}")
        _print_rows(r)
        rows += r
    table = pd.DataFrame(rows)
    pivot = table.pivot(index="predictor", columns="scorer", values="score").reindex(predictors or BASELINES)
    typer.echo("\n" + pivot.to_string(float_format=lambda x: f"{x:.4f}"))
    if out:
        table.to_csv(out, sep="\t", index=False)


@app.command()
def breakage(predictor: str = typer.Argument("default"), config: Optional[Path] = ConfigOpt,
             split: str = typer.Option("all", "--split", "-s"), unseal: bool = UnsealOpt,
             top: int = 10, out: Optional[Path] = None):
    """Per-molecule count of Rhea reactions a predictor would unbalance."""
    obj = _objective(config, ["reaction_breakage"])
    split = obj.check_split(split, unseal)
    s = obj.scorers["reaction_breakage"]
    t = s.score(predictor, split)
    names = data.chebi_smiles(obj.cfg).set_index("compound_id").name
    f = t.frame.assign(name=t.frame.chebi.map(names)).sort_values(["n_break", "chebi"], ascending=[False, True])
    for k, v in s.summary(t).items():
        typer.echo(f"{k}: {v}")
    cols = ["chebi", "name", "n_rxn", "n_break", "delta_charge", "delta_h", "smiles", "pred"]
    typer.echo(f[f.breaks][cols].head(top).to_string(index=False))
    if out:
        f[cols + ["split"]].to_csv(out, sep="\t", index=False)


@app.command()
def disagreements(predictor: str = typer.Argument("default"), config: Optional[Path] = ConfigOpt,
                  out: Path = typer.Option(Path("data/disagreements.tsv"))):
    """Rhea mapping rows (train + dev) where the predictor picks a different ChEBI ID."""
    from ph73_predict.scoring.rhea_mapping import disagreements as find

    obj = _objective(config, ["rhea_mapping"])
    obj.scorers["rhea_mapping"].params["rows"] = "all"
    t = obj.scorers["rhea_mapping"].score(predictor, "open")
    d = find(t, data.chebi_smiles(obj.cfg).set_index("compound_id").name)
    d.to_csv(out, sep="\t", index=False)
    typer.echo(f"{len(d)} disagreements -> {out}\n{d.kind.value_counts().to_string()}")


@hc_app.command("freeze")
def hc_freeze(config: Optional[Path] = ConfigOpt):
    """Copy the current rules to data/baseline/protonation.py (the accepted baseline)."""
    typer.echo(f"froze {hillclimb.freeze(load_config(config))}")


@hc_app.command("compare")
def hc_compare(candidate: str, baseline: str, config: Optional[Path] = ConfigOpt,
               split: str = SplitOpt, unseal: bool = UnsealOpt, scorer: Optional[List[str]] = ScorerOpt):
    """Paired comparison of two predictors under the combined objective."""
    obj = _objective(config, scorer)
    c = obj.compare(candidate, baseline, obj.check_split(split, unseal))
    typer.echo("\n".join(hillclimb.format_comparison(c)))


@hc_app.command("round")
def hc_round(note: str = typer.Option(..., help="the change being tested"), config: Optional[Path] = ConfigOpt,
             scorer: Optional[List[str]] = ScorerOpt):
    """Working-tree rules vs the frozen baseline on train and dev; logged to data/hillclimb_rounds.tsv."""
    obj = _objective(config, scorer)
    base = str(hillclimb.baseline_path(obj.cfg))
    comps = [obj.compare("default", base, split) for split in ("train", "dev")]
    for c in comps:
        typer.echo("\n".join(hillclimb.format_comparison(c)))
    hillclimb.log_round(obj.cfg, note, comps)


@audit_app.command("rhea")
def audit_rhea(smarts: List[str], config: Optional[Path] = ConfigOpt):
    """Charge Rhea gives atom :1 of each SMARTS on train targets."""
    from ph73_predict.audit import rhea_audit

    typer.echo("\n".join(rhea_audit(load_config(config), smarts)))


@audit_app.command("exp")
def audit_exp(smarts: Optional[List[str]] = typer.Argument(None, help="default: every rule of --rules"),
              rules: str = typer.Option("cleanroom", help="cleanroom or rhea_fitted"),
              config: Optional[Path] = ConfigOpt):
    """Measured pKa of each group, from single-site molecules (needs fetch --exp-pka)."""
    from ph73_predict import protonation
    from ph73_predict.audit import build_exp_pka, exp_audit, load_single_site, rule_smarts

    cfg = load_config(config)
    if not cfg.path("exp_pka.tsv").exists():
        build_exp_pka(cfg)
    d = load_single_site(cfg)
    ruleset = protonation.CLEANROOM_RULES if rules == "cleanroom" else protonation.RHEA_FITTED_RULES
    groups = [("", s) for s in smarts] if smarts else rule_smarts(ruleset)
    typer.echo(f"single-site molecules: {len(d)}")
    for label, s in groups:
        if label:
            typer.echo(f"## {label}")
        typer.echo(exp_audit(d, s, cfg.ph))


@app.command()
def bundle(version: str, config: Optional[Path] = ConfigOpt,
           predictors: Optional[List[str]] = typer.Option(None, "--predictor", help="default: original rhea_fitted default")):
    """Write the Zenodo bundle (Parquet + data card) under data/release/ (scores all splits; logged)."""
    from ph73_predict.bundle import make_bundle

    obj = _objective(config, ["rhea_mapping", "reaction_breakage"])
    obj.check_split("all", True)
    obj.scorers["rhea_mapping"].params["rows"] = "all"
    tables = {p: obj.scorers["rhea_mapping"].score(p, "all").frame for p in predictors or ["original", "rhea_fitted", "default"]}
    brk = obj.scorers["reaction_breakage"].score("default", "all").frame
    out = make_bundle(obj.cfg, version, tables, brk.drop(columns=["unit", "cluster", "weight"]))
    typer.echo(f"wrote {out} and {out}.tar")


@app.command("zenodo-upload")
def zenodo_upload(bundle_dir: Path, sandbox: bool = False, new_version_of: Optional[int] = None,
                  draft: Optional[int] = None, publish: bool = False):
    """Upload a bundle to Zenodo as a draft (needs ZENODO_TOKEN; --publish mints a DOI)."""
    from ph73_predict.bundle import zenodo_upload as upload

    token = os.environ.get("ZENODO_TOKEN")
    if not token:
        raise typer.BadParameter("ZENODO_TOKEN is not set (a Zenodo token with the deposit:write scope)")
    dep = upload(bundle_dir, token, sandbox, new_version_of, draft, publish)
    typer.echo(f"deposit: {dep['links']['html']}\nstate: {dep['state']} | published: {dep['submitted']}")


if __name__ == "__main__":
    app()
