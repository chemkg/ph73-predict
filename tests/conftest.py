"""A miniature data directory: two Rhea reactions and a few mapping rows."""

import pandas as pd
import pytest

from ph73_predict.config import load_config
from ph73_predict.reactions import build_group_pairs

ATP, ADP, PI, WATER, H = "30616", "456216", "43474", "15377", "15378"
ATP_SMILES = "Nc1ncnc2c1ncn2[C@@H]1O[C@H](COP(=O)([O-])OP(=O)([O-])OP(=O)([O-])[O-])[C@@H](O)[C@H]1O"
ADP_SMILES = "Nc1ncnc2c1ncn2[C@@H]1O[C@H](COP(=O)([O-])OP(=O)([O-])[O-])[C@@H](O)[C@H]1O"
ATP_MAPPED = (
    "[NH2:1][c:2]1[n:3][cH:4][n:5][c:6]2[c:7]1[n:8][cH:9][n:10]2[C@@H:11]1[O:12][C@H:13]"
    "([CH2:14][O:15][P:16](=[O:17])([O-:18])[O:19][P:20](=[O:21])([O-:22])[O:23][P:29](=[O:30])"
    "([O-:31])[O-:32])[C@@H:24]([OH:25])[C@H:26]1[OH:27].[OH2:28]>>[NH2:1][c:2]1[n:3][cH:4][n:5]"
    "[c:6]2[c:7]1[n:8][cH:9][n:10]2[C@@H:11]1[O:12][C@H:13]([CH2:14][O:15][P:16](=[O:17])([O-:18])"
    "[O:19][P:20](=[O:21])([O-:22])[O-:23])[C@@H:24]([OH:25])[C@H:26]1[OH:27].[OH:28][P:29](=[O:30])"
    "([O-:31])[O-:32]"
)
# glycyl-glycine hydrolysis: the far amine and carboxylate are untouched
GG_MAPPED = ("[NH3+:1][CH2:2][C:3](=[O:4])[NH:5][CH2:6][C:7](=[O:8])[O-:9].[OH2:10]>>"
             "[NH3+:1][CH2:2][C:3](=[O:4])[O-:10].[NH3+:5][CH2:6][C:7](=[O:8])[O-:9]")


@pytest.fixture
def cfg(tmp_path):
    c = load_config(overrides={"data_dir": str(tmp_path), "processes": 1, "bootstrap": {"n": 50, "seed": 0}})
    pd.DataFrame([
        dict(master="13065", lr="13066", generic=False, balanced=True, rhea_mapped=False, split="dev", mapped_rxn=""),
        dict(master="99999", lr="99998", generic=False, balanced=True, rhea_mapped=False, split="dev", mapped_rxn=""),
    ]).to_csv(tmp_path / "reactions.tsv", sep="\t", index=False)
    parts = [("13065", 0, 0, ATP, ATP_SMILES), ("13065", 1, 0, WATER, "O"), ("13065", 2, 1, ADP, ADP_SMILES),
             ("13065", 3, 1, PI, "OP(=O)([O-])[O-]"), ("13065", 4, 1, H, "[H+]"),
             ("99999", 0, 0, "57949", "[NH3+]CC(=O)NCC(=O)[O-]"), ("99999", 1, 0, WATER, "O"),
             ("99999", 2, 1, "57305", "[NH3+]CC(=O)[O-]"), ("99999", 3, 1, "57305", "[NH3+]CC(=O)[O-]")]
    pd.DataFrame(parts, columns=["master", "pos", "side", "chebi", "smiles"]).to_csv(
        tmp_path / "participants.tsv", sep="\t", index=False)
    pd.DataFrame([
        dict(master="13065", source="rxnmapper", confidence="0.35", chebi=f"{ATP},{WATER}>>{ADP},{PI}",
             mapped_rxn=ATP_MAPPED),
        dict(master="99999", source="rxnmapper", confidence="0.9", chebi=f"57949,{WATER}>>57305,57305",
             mapped_rxn=GG_MAPPED),
    ]).to_csv(tmp_path / "atom_maps.tsv", sep="\t", index=False)
    build_group_pairs(c)
    pd.DataFrame([
        dict(compound_id="15366", name="acetic acid", smiles="CC(O)=O"),
        dict(compound_id="30089", name="acetate", smiles="CC([O-])=O"),
        dict(compound_id="16449", name="alanine", smiles="CC(N)C(O)=O"),
        dict(compound_id="57972", name="alanine zwitterion", smiles="C[C@H]([NH3+])C([O-])=O"),
    ]).to_csv(tmp_path / "chebi_smiles.tsv", sep="\t", index=False)
    pd.DataFrame([
        dict(src="15366", tgt="30089", origin="computation", src_name="acetic acid", tgt_name="acetate",
             src_can="CC(=O)O", tgt_can="CC(=O)[O-]", split="dev", identity=False),
        dict(src="16449", tgt="16449", origin="computation", src_name="alanine", tgt_name="alanine",
             src_can="CC(N)C(=O)O", tgt_can="CC(N)C(=O)O", split="dev", identity=True),
    ]).to_csv(tmp_path / "bench.tsv", sep="\t", index=False)
    return c
