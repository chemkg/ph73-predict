"""A deliberately bad predictor for tests: neutralise everything."""

from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize

_u = rdMolStandardize.Uncharger()


def predict(smiles):
    return Chem.MolToSmiles(_u.uncharge(Chem.MolFromSmiles(smiles)))
