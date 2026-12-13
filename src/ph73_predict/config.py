"""Configuration: data location, scorers and the hill-climb acceptance policy.

The defaults live in ``resources/default_config.yaml``. A user file given with
``--config`` is merged over them, scorer by scorer.

>>> cfg = load_config()
>>> cfg.ph
7.3
>>> sorted(cfg.enabled_scorers())
['iupac_pka', 'reaction_breakage', 'reaction_invariance', 'rhea_mapping']
>>> cfg.scorers['rhea_mapping'].weight
0.25
>>> load_config(overrides={'scorers': {'rhea_mapping': {'enabled': False}}}).enabled_scorers()
['iupac_pka', 'reaction_invariance', 'reaction_breakage']
"""

from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any, Optional

import yaml

DEFAULT_CONFIG = resources.files("ph73_predict") / "resources" / "default_config.yaml"


@dataclass
class ScorerConfig:
    enabled: bool = True
    weight: float = 1.0
    params: dict = field(default_factory=dict)
    # "module:Class" for a scorer that is not built in
    cls: Optional[str] = None


@dataclass
class Config:
    ph: float
    data_dir: Path
    processes: int
    bootstrap_n: int
    seed: int
    scorers: dict
    combined_rule: str
    veto: list

    def enabled_scorers(self) -> list:
        return [name for name, s in self.scorers.items() if s.enabled]

    def path(self, *parts: str) -> Path:
        return self.data_dir.joinpath(*parts)


def _merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path: Optional[Path] = None, overrides: Optional[dict] = None) -> Config:
    raw = yaml.safe_load(DEFAULT_CONFIG.read_text())
    if path is not None:
        raw = _merge(raw, yaml.safe_load(Path(path).read_text()) or {})
    if overrides:
        raw = _merge(raw, overrides)
    scorers = {}
    for name, s in raw["scorers"].items():
        s = dict(s)
        cls = s.pop("class", None)
        scorers[name] = ScorerConfig(cls=cls, params=s.pop("params", None) or {}, **s)
    acc: dict[str, Any] = raw["acceptance"]
    if acc["combined"] not in ("ci", "mean"):
        raise ValueError(f"acceptance.combined must be 'ci' or 'mean', not {acc['combined']!r}")
    return Config(
        ph=float(raw["ph"]),
        data_dir=Path(raw["data_dir"]),
        processes=int(raw["processes"]),
        bootstrap_n=int(raw["bootstrap"]["n"]),
        seed=int(raw["bootstrap"]["seed"]),
        scorers=scorers,
        combined_rule=acc["combined"],
        veto=list(acc.get("veto") or []),
    )
