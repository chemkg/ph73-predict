"""Named predictors: SMILES in, SMILES of the pH 7.3 major microspecies out.

A predictor spec is one of

* a built-in name (see :data:`BUILTIN`);
* a path to a Python file that defines ``predict_major_microspecies(smiles)``
  or ``predict(smiles)`` (e.g. a frozen copy of ``protonation.py``, which is how
  the hill-climb compares working-tree rules against the last accepted ones);
* ``module:attribute`` naming such a function.

>>> predictor("identity")("CC(O)=O")
'CC(O)=O'
>>> predictor("default")("CC(O)=O")
'CC(=O)[O-]'
>>> predictor("rhea_fitted")("OC(=O)C1=NCCC1")
'O=C([O-])C1=[NH+]CCC1'
>>> canonical_prediction("default", "OC(C)=O")
'CC(=O)[O-]'
"""

import importlib
import importlib.util
from functools import lru_cache
from pathlib import Path
from typing import Callable, Optional

from rdkit import Chem, RDLogger

from ph73_predict import original_rules, protonation

RDLogger.DisableLog("rdApp.*")

Predictor = Callable[[str], Optional[str]]

BUILTIN = {
    "identity": "change nothing",
    "default": "clean-room rules (measured pKa + textbook; the default)",
    "cleanroom": "same as default",
    "rhea_fitted": "rules fitted to Rhea's mapping, then hill-climbed on measured pKa",
    "original": "the rule set as first committed (frozen)",
    "dimorphite": "Dimorphite-DL 2.1.0 at pH 7.3, precision 0 (needs the 'dimorphite' extra)",
}


def _dimorphite(smiles: str) -> Optional[str]:
    from dimorphite_dl import protonate_smiles

    out = protonate_smiles(smiles, ph_min=7.3, ph_max=7.3, precision=0.0, max_variants=1)
    return out[0] if out else smiles


def _from_file(path: Path) -> Predictor:
    spec = importlib.util.spec_from_file_location(f"ph73_candidate_{path.stem}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return getattr(mod, "predict_major_microspecies", None) or mod.predict


@lru_cache(maxsize=None)
def predictor(spec: str) -> Predictor:
    """Resolve a predictor spec to a function."""
    if spec == "identity":
        return lambda s: s
    if spec in ("default", "cleanroom"):
        return protonation.predict_major_microspecies
    if spec == "rhea_fitted":
        return lambda s: protonation.predict_major_microspecies(s, protonation.RHEA_FITTED_RULES)
    if spec == "original":
        return original_rules.predict_major_microspecies
    if spec == "dimorphite":
        return _dimorphite
    if spec.endswith(".py"):
        return _from_file(Path(spec))
    if ":" in spec:
        module, attr = spec.split(":")
        return getattr(importlib.import_module(module), attr)
    raise ValueError(f"Unknown predictor {spec!r}; built-ins are {', '.join(BUILTIN)}")


def canonical(smiles: Optional[str]) -> Optional[str]:
    """Canonical SMILES, or None if it does not parse.

    >>> canonical("OC(C)=O")
    'CC(=O)O'
    >>> canonical("nonsense") is None
    True
    """
    m = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    return Chem.MolToSmiles(m) if m is not None else None


def canonical_prediction(spec: str, smiles: str) -> Optional[str]:
    """Run a predictor and canonicalise its output (None if it fails to parse)."""
    return canonical(predictor(spec)(smiles))
