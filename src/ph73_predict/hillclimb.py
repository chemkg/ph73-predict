"""Hill-climbing support: freeze the accepted rules, compare a candidate, log rounds.

A round compares the working-tree rules (``default``) with the last accepted
copy (``data/baseline/protonation.py``) on train and dev under the combined
objective; the acceptance policy (``acceptance`` in the config) decides.
"""

import datetime
import shutil
from importlib import resources
from pathlib import Path

from ph73_predict.config import Config
from ph73_predict.scoring.objective import Comparison


def baseline_path(cfg: Config) -> Path:
    return cfg.path("baseline", "protonation.py")


def freeze(cfg: Config) -> Path:
    """Copy the current rules to the baseline file."""
    dest = baseline_path(cfg)
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(resources.files("ph73_predict") / "protonation.py", dest)
    return dest


def format_comparison(c: Comparison) -> list:
    lines = [f"{c.candidate} vs {c.baseline} on {c.split}"]
    for n, p in c.per_scorer.items():
        lines.append(f"  {n:22s} {p.diff:+.4f} [{p.lo:+.4f}, {p.hi:+.4f}]  fixed {p.fixed}  broken {p.broken}")
    p = c.combined
    lines.append(f"  {'combined':22s} {p.diff:+.4f} [{p.lo:+.4f}, {p.hi:+.4f}]  -> {c.verdict}")
    return lines


def log_round(cfg: Config, note: str, comparisons: list) -> None:
    path = cfg.path("hillclimb_rounds.tsv")
    new = not path.exists()
    with path.open("a") as f:
        if new:
            f.write("time\tnote\tsplit\tscorer\tdiff\tlo\thi\tfixed\tbroken\tverdict\n")
        now = datetime.datetime.now().isoformat(timespec="seconds")
        for c in comparisons:
            for n, p in [*c.per_scorer.items(), ("combined", c.combined)]:
                f.write(f"{now}\t{note}\t{c.split}\t{n}\t{p.diff:.5f}\t{p.lo:.5f}\t{p.hi:.5f}\t"
                        f"{p.fixed}\t{p.broken}\t{c.verdict}\n")
