# ph73-predict tasks

default:
    @just --list

# install with all extras
install:
    uv sync --all-extras

# full test suite: pytest + doctests
test:
    uv run pytest

# doctests only
doctest:
    uv run pytest src

# download Rhea, ChEBI (Rhea snapshot) and the IUPAC pKa data into data/
fetch:
    uv run ph73-predict fetch

# build the benchmark tables and atom-map the Rhea reactions
prepare:
    uv run ph73-predict prepare
    uv run ph73-predict map-reactions

# everything from scratch
data: fetch prepare

# score the default rules on dev, component by component
score split="dev":
    uv run ph73-predict score default --split {{split}}

# all baselines x all scorers
benchmark split="dev":
    uv run ph73-predict benchmark --split {{split}} --out data/benchmark_{{split}}.tsv

# hill-climb: freeze the accepted rules (run before editing protonation.py)
freeze:
    uv run ph73-predict hillclimb freeze

# hill-climb: one round, working tree vs frozen baseline
round note:
    uv run ph73-predict hillclimb round --note "{{note}}"
