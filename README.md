# ph73-predict

Open, rule-based prediction of the **major microspecies at pH 7.3**, the
protonation state Rhea uses for reaction participants, plus a modular
benchmark for improving the rules.

The predictor uses only RDKit: SMARTS rules for acidic and basic groups and a
few heuristics for groups that interact. It is meant to replace the
ChemAxon-computed rows of Rhea's
[`chebi_pH7_3_mapping.tsv`](https://ftp.expasy.org/databases/rhea/tsv/chebi_pH7_3_mapping.tsv).
It started in chemkg/chemrof PR #102; this repo keeps that history.

```sh
uv tool install git+https://github.com/chemkg/ph73-predict
ph73-predict predict "NCC(O)=O" "OC(=O)CC(O)(CC(O)=O)C(O)=O"
# NCC(O)=O                      [NH3+]CC(=O)[O-]
# OC(=O)CC(O)(CC(O)=O)C(O)=O    O=C([O-])CC(O)(CC(=O)[O-])C(=O)[O-]
```

```python
from ph73_predict import predict_major_microspecies
predict_major_microspecies("CC(O)COP(O)(O)=O")   # 'CC(O)COP(=O)([O-])[O-]'
```

## Why Rhea uses the pH 7.3 forms

Rhea writes every reaction with each participant in its major protonation
state at pH 7.3, close to cytosolic pH. Two things follow.

- The participants carry the charges they have in the cell, so a reaction is
  balanced for charge as well as for atoms.
- The protons a reaction releases or takes up are explicit, as H⁺.

ATP hydrolysis ([RHEA:13065](https://www.rhea-db.org/rhea/13065)) shows this.
At pH 7.3, ATP is ATP⁴⁻, ADP is ADP³⁻ and phosphate is HPO₄²⁻:

    ATP⁴⁻ + H₂O  →  ADP³⁻ + HPO₄²⁻ + H⁺        charge: −4 = −3 −2 +1

The H⁺ is needed for the charges and H atoms to balance. Written with the
neutral forms, the same reaction needs no H⁺:

    ATP + H₂O  →  ADP + H₃PO₄                   H: 16 + 2 = 15 + 3

So the H⁺ coefficient of every Rhea reaction depends on the protonation state
chosen for each participant. Change one participant's form and every reaction
it takes part in stops balancing unless its H⁺ coefficient is curated again.
The `reaction_breakage` scorer counts exactly that.

Rhea computes these forms with ChemAxon: every row of the mapping that maps an
entry to a *different* ChEBI entity is labelled `computation`. This project
gives an open alternative.

## Rule sets

| name | what it is |
|---|---|
| `default` (= `cleanroom`) | rules derived only from measured pKa (CC BY 4.0 data) and textbook group pKas, never from Rhea; each rule's evidence is in `PROVENANCE` ([docs/cleanroom.md](docs/cleanroom.md)) |
| `rhea_fitted` | rules written against Rhea's mapping, then hill-climbed against measured pKa ([docs/benchmark.md](docs/benchmark.md), [docs/hillclimb_log.md](docs/hillclimb_log.md)) |
| `original` | the rule set as first committed (frozen, for comparison) |
| `identity` | change nothing: the input as given |
| `dimorphite` | Dimorphite-DL 2.1.0 at pH 7.3 (`uv sync --extra dimorphite`) |

Any Python file that defines `predict_major_microspecies(smiles)` (or
`predict`) is also a predictor: pass its path wherever a predictor is expected.

## Scoring

A hill-climbing loop needs one number to decide whether a rule change is kept.
Here that number is a weighted mean of independent scorers. Each scorer is a
class behind one interface (`ph73_predict.scoring.Scorer`). The scorers that
are switched on, and their weights, come from a config file
([`resources/default_config.yaml`](src/ph73_predict/resources/default_config.yaml);
`ph73-predict show-config` prints it). A scorer from another package can be
plugged in with `class: module:Class`.

Every scorer returns one value in [0, 1] per scored unit, with a weight and a
bootstrap cluster. The unit set does not depend on the predictor, so two rule
sets can be compared unit by unit. The same scorers are used by
`ph73-predict score` / `benchmark`, which report each component, and by
`ph73-predict hillclimb`, which accepts or rejects a change.

| scorer | default weight | ground truth | uses ChemAxon output? |
|---|---|---|---|
| `iupac_pka` | 1.0 | measured pKa | no |
| `reaction_invariance` | 0.5 | self-consistency across Rhea reactions | no |
| `rhea_mapping` | 0.25 | Rhea's mapping | **yes**: it *is* ChemAxon's choices |
| `reaction_breakage` | 0.25 | cost of changing Rhea | **yes**: relative to Rhea's current forms |
| `proton_release` | off | measured proton release | stub (no independent source) |

### `iupac_pka`: measured pKa

The main independent ground truth. For each molecule in the
[IUPAC Digitized pKa Dataset](https://github.com/IUPAC/Dissociation-Constants)
(high-confidence subset; 20–30 °C, water, not "Uncertain") the expected net
charge at pH 7.3 is `#(pKaH > 7.3) − #(pKa < 7.3)`. Molecules with a pK within
0.5 of 7.3, or with fewer pKas than ionisable groups, are dropped. This checks
the charge, not which atom carries it. Split by InChIKey: 25% train, 25% dev,
50% sealed.

The dataset is CC BY-NC 4.0, so it is cloned into `data/` and only aggregate
scores are published.

### `rhea_mapping`: agreement with Rhea (= ChemAxon)

Does the prediction pick the same ChEBI entity as Rhea's mapping? The
predicted structure is looked up in ChEBI. If it is not there, the entry maps
to itself, as in Rhea's file. By default only "changed" rows count, where Rhea
maps to a different entity; on all rows "change nothing" already scores 0.92.

**This measures agreement with ChemAxon, not chemical truth.** A rule that
fixes a real ChemAxon error loses points here. That is why its weight is low.
Split by target ID: 80% train, 10% dev, 10% sealed (the PR #102 splits).

### `reaction_invariance`: unchanged groups keep their charge

An ionisable group that a reaction does not touch should carry the same
predicted charge on both sides. This scorer checks it across Rhea:

1. Each Rhea reaction (left-to-right RXN file of each master ID) is
   atom-mapped. Rhea's own map is used where the RXN file has one. **Rhea
   release 143 ships none**: its website shows RXNMapper maps, but they are not
   in the downloadable files. So all maps come from
   [RXNMapper](https://github.com/rxn4chemistry/rxnmapper), run locally
   (`ph73-predict map-reactions`, `uv sync --extra mapping`).
2. The reaction centre is every atom whose mapped neighbours change, or whose
   H count changes once both sides are neutralised.
3. Ionisable groups are found with a broad detector that is independent of the
   rules ([`groups.py`](src/ph73_predict/groups.py)). A group is the ionisable
   atom plus, for oxyacids and amidines, the central atom and its heteroatoms,
   so the choice of which carboxylate O carries the charge does not matter. A
   group is paired with its image on the other side if all its atoms map onto
   one group there and none is in the centre.
4. Each participant is predicted on its own. A pair scores 1 if both sides get
   the same group charge.

A reaction centre close to a group can genuinely shift its pKa, so groups
within `min_distance_bonds` (default 3) bonds of the centre are skipped. This
is a soft penalty in the objective, not a hard constraint. The predictor is
only compared with itself, so there is no ChemAxon input. Clusters are
reactions; split by Rhea master ID.

### `reaction_breakage`: cost of adoption

For every participant of a balanced, fully defined Rhea reaction: if the
prediction differs in charge or H count from the form Rhea uses now, every
reaction the molecule takes part in (with a non-zero net coefficient) stops
balancing, because the curated H⁺ coefficient stays as it is. The scorer
weights each molecule by its number of reactions:
`1 − reactions broken / reactions involved`. `ph73-predict breakage` reports
the per-molecule counts, the total, and the number of reactions that break
when all predictions are adopted together (changes can cancel within a
reaction).

This is a **cost**, not a correctness measure. Rhea's current participants
are ChemAxon's forms, so a correct fix to a ChemAxon error also scores as a
cost here. Use it to rank disagreements by how much curation they would
trigger.

### `proton_release`: measured proton release (stub)

Where an independent source gives the number of protons a reaction releases
at a given pH, the predicted H⁺ coefficient can be scored against it. The
scorer is implemented but off: it needs a TSV (`master`, `delta_h`) as
`params.path`, and no suitable source was found.

- eQuilibrator and the component-contribution data behind it take their
  species pKas from ChemAxon, so they are circular here.
- NIST's TECRDB holds measured apparent equilibrium constants at several pH
  values, from which proton release can in principle be derived. It is not
  mapped to Rhea, and the derivation needs the same pKas we are testing.
- Alberty's tables are built from measured pKas but cover a few hundred
  reactions and are not mapped to Rhea.

### The circularity caveat

Only `iupac_pka` and `reaction_invariance` are independent of ChemAxon.
`rhea_mapping` rewards reproducing ChemAxon, including its errors, and
`reaction_breakage` measures distance from ChemAxon's current forms. Their
default weights are low, and their results should be read with that in mind. The clean-room `default` rules were derived without looking at
Rhea; the `rhea_fitted` rules were not.

## Results

Rhea release 143 (2026-11-04) and its ChEBI snapshot. 113,663 mapping rows
with usable structures, 8,390 of them changed. 18,997 Rhea reactions: 14,711
with defined structures, 14,603 of those balanced. RXNMapper mapped 14,425
reactions (285 exceed its 512-token limit), giving 54,647 untouched group
pairs in 11,910 reactions.

Dev split (`ph73-predict benchmark --split dev`; 95% intervals in
`data/benchmark_dev.tsv`):

| predictor | iupac_pka (w 1) | reaction_invariance (w 0.5) | rhea_mapping (w 0.25, ChemAxon) | reaction_breakage (w 0.25, cost) | **combined** |
|---|---|---|---|---|---|
| identity | 0.486 [0.452, 0.520] | 0.9966 [0.9946, 0.9984] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | **0.617** |
| dimorphite | 0.764 [0.737, 0.790] | 0.9990 [0.9978, 0.9998] | 0.818 [0.788, 0.847] | 0.900 [0.845, 0.937] | **0.847** |
| original | 0.866 [0.843, 0.888] | 0.9986 [0.9974, 0.9996] | 0.915 [0.893, 0.938] | 0.972 [0.942, 0.988] | **0.918** |
| rhea_fitted | 0.918 [0.897, 0.935] | 0.9986 [0.9974, 0.9996] | 0.918 [0.895, 0.940] | 0.982 [0.970, 0.989] | **0.946** |
| default | 0.920 [0.900, 0.937] | 0.9996 [0.9988, 1.0000] | 0.908 [0.886, 0.932] | 0.980 [0.968, 0.988] | **0.946** |

n: 887 IUPAC molecules; 5,000 group pairs in 1,105 reactions; 861 changed Rhea rows; 1,148 reaction participants (4,662 participations).

Train + dev (`--split all`; the sealed splits were not scored):

| predictor | iupac_pka (w 1) | reaction_invariance (w 0.5) | rhea_mapping (w 0.25, ChemAxon) | reaction_breakage (w 0.25, cost) | **combined** |
|---|---|---|---|---|---|
| identity | 0.475 [0.451, 0.500] | 0.9969 [0.9962, 0.9974] | 0.000 [0.000, 0.001] | 1.000 [1.000, 1.000] | **0.612** |
| dimorphite | 0.763 [0.744, 0.783] | 0.9989 [0.9986, 0.9992] | 0.812 [0.803, 0.822] | 0.870 [0.798, 0.920] | **0.841** |
| original | 0.858 [0.843, 0.875] | 0.9989 [0.9986, 0.9992] | 0.915 [0.908, 0.923] | 0.960 [0.918, 0.983] | **0.913** |
| rhea_fitted | 0.916 [0.904, 0.930] | 0.9989 [0.9985, 0.9992] | 0.918 [0.910, 0.925] | 0.961 [0.920, 0.984] | **0.943** |
| default | 0.918 [0.905, 0.932] | 0.9998 [0.9996, 0.9999] | 0.903 [0.895, 0.911] | 0.957 [0.914, 0.980] | **0.942** |

n: 1,722 IUPAC molecules; 41,944 group pairs in 9,375 reactions; 7,534 changed Rhea rows; 10,290 reaction participants (51,448 participations).

| predictor | molecules changed | participations broken | reactions broken (all adopted together) | reactions with an inconsistent group |
|---|---|---|---|---|
| identity | 0 / 10,290 | 0 / 51,448 | 0 | 119 / 9,375 |
| dimorphite | 1,928 / 10,290 | 6,710 / 51,448 | 3,841 | 44 / 9,375 |
| original | 460 / 10,290 | 2,057 / 51,448 | 1,663 | 46 / 9,375 |
| rhea_fitted | 453 / 10,290 | 1,991 / 51,448 | 1,623 | 47 / 9,375 |
| default | 549 / 10,290 | 2,225 / 51,448 | 1,671 | 8 / 9,375 |

Hill-climb baseline under the combined objective (`ph73-predict hillclimb
compare default B --split S`; paired difference default − B, 95% interval):

```
default vs rhea_fitted on train
  iupac_pka              +0.0012 [+0.0000, +0.0036]  fixed 1  broken 0
  rhea_mapping           -0.0150 [-0.0185, -0.0117]  fixed 10  broken 110
  reaction_invariance    +0.0009 [+0.0006, +0.0012]  fixed 34  broken 0
  reaction_breakage      -0.0049 [-0.0074, -0.0032]  fixed 22  broken 111
  combined               -0.0017 [-0.0027, -0.0002]  -> REJECT (worse)
default vs rhea_fitted on dev
  iupac_pka              +0.0023 [+0.0000, +0.0056]  fixed 2  broken 0
  rhea_mapping           -0.0093 [-0.0184, +0.0000]  fixed 3  broken 11
  reaction_invariance    +0.0010 [+0.0002, +0.0020]  fixed 5  broken 0
  reaction_breakage      -0.0013 [-0.0053, +0.0021]  fixed 5  broken 12
  combined               +0.0001 [-0.0018, +0.0020]  -> NO CLEAR CHANGE (within noise)
default vs original on train
  iupac_pka              +0.0671 [+0.0515, +0.0850]  fixed 57  broken 1
  rhea_mapping           -0.0126 [-0.0162, -0.0092]  fixed 27  broken 111
  reaction_invariance    +0.0009 [+0.0006, +0.0012]  fixed 34  broken 1
  reaction_breakage      -0.0045 [-0.0069, -0.0028]  fixed 31  broken 114
  combined               +0.0316 [+0.0237, +0.0405]  -> ACCEPT
default vs original on dev
  iupac_pka              +0.0541 [+0.0383, +0.0711]  fixed 52  broken 4
  rhea_mapping           -0.0070 [-0.0162, +0.0024]  fixed 5  broken 11
  reaction_invariance    +0.0010 [+0.0002, +0.0020]  fixed 5  broken 0
  reaction_breakage      +0.0088 [-0.0040, +0.0323]  fixed 7  broken 13
  combined               +0.0275 [+0.0200, +0.0364]  -> ACCEPT
default vs dimorphite on train
  iupac_pka              +0.1545 [+0.1269, +0.1868]  fixed 159  broken 30
  rhea_mapping           +0.0913 [+0.0824, +0.0995]  fixed 714  broken 105
  reaction_invariance    +0.0009 [+0.0005, +0.0013]  fixed 40  broken 7
  reaction_breakage      +0.0878 [+0.0198, +0.1779]  fixed 1347  broken 118
  combined               +0.0999 [+0.0836, +0.1186]  -> ACCEPT
default vs dimorphite on dev
  iupac_pka              +0.1556 [+0.1274, +0.1860]  fixed 172  broken 34
  rhea_mapping           +0.0906 [+0.0677, +0.1153]  fixed 92  broken 14
  reaction_invariance    +0.0006 [-0.0006, +0.0020]  fixed 5  broken 2
  reaction_breakage      +0.0807 [+0.0491, +0.1285]  fixed 166  broken 16
  combined               +0.0993 [+0.0839, +0.1154]  -> ACCEPT
```

A null round (`hillclimb freeze`, then `hillclimb round` with no edit) gives
exactly 0 on every component, as it should.

With the default weights the clean-room rules are tied with the Rhea-fitted
rules on dev, and slightly behind on train. The independent scorers prefer the
clean-room rules (IUPAC +0.001 to +0.002, invariance +0.001, both with
intervals at or above zero); the two ChemAxon-derived scorers prefer the
Rhea-fitted rules, which were fitted to them. That is the circularity caveat
in numbers: how much weight the ChemAxon-derived scorers get decides which
rule set "wins".

Notes:

- `identity` keeps Rhea's own participant forms, so it scores 1.0 on breakage
  by construction. Its invariance score is that of ChemAxon's forms.
- Dimorphite-DL with `max_variants=1` is not deterministic; its scores are a
  rough baseline.
- `reaction_invariance` is near its ceiling for every rule set. Most
  untouched groups are ones no rule set charges differently across a reaction;
  the remaining failures are mostly symmetric choices, such as which N of a
  piperazine gets the proton.

Top 10 molecules by reactions broken (`ph73-predict breakage default`,
train + dev molecules; full table with `--out`):

| ChEBI | name | reactions broken | Δcharge | note |
|---|---|---|---|---|
| CHEBI:58210 | FMN(3-) | 848 | +1 | Rhea deprotonates flavin N3-H (pKa ~10); the rules do not |
| CHEBI:57692 | FAD(3-) | 188 | +1 | same flavin N3-H |
| CHEBI:16301 | nitrite | 72 | +1 | nitrous acid pKa 3.3: the rules have no rule for it (gap) |
| CHEBI:76565 | 2-ammonioprop-2-enoate | 20 | -1 | enamine N: the rules leave it neutral |
| CHEBI:57694 | quercetin-7-olate | 15 | +1 | flavone 7-OH: dropped from the clean-room rules (measured median pKa 7.35) |
| POLYMER:12939 |  | 15 | +1 | deazaflavin (F420-type) N3-H in a Rhea polymer |
| CHEBI:18421 | superoxide | 14 | +1 | superoxide (radical): no rule (gap) |
| CHEBI:57545 | luteolin-7-olate | 14 | +1 | flavone 7-OH, as above |
| CHEBI:58539 | L-dehydroascorbate | 14 | +1 | Rhea form is a C-anion |
| CHEBI:59513 | monodehydro-L-ascorbate(1-) | 13 | +1 | radical anion (gap) |

The flavin entries dominate: FMN and FAD take part in about a thousand Rhea
reactions, and Rhea's forms deprotonate the flavin N3-H, whose measured pKa is
about 10. Adopting the rules there would be correct but expensive.

## Running everything

```sh
just install                  # uv sync --all-extras
just fetch                    # Rhea, Rhea's ChEBI snapshot, IUPAC pKa data -> data/
just prepare                  # benchmark tables; atom-map Rhea reactions (~15 min on a laptop CPU)
just benchmark dev            # every baseline x every scorer
uv run ph73-predict score default --split dev --details data/details
uv run ph73-predict breakage default --top 20 --out data/breakage.tsv
uv run ph73-predict disagreements default
just test                     # pytest + doctests
```

Hill-climbing: freeze the accepted rules, edit
[`protonation.py`](src/ph73_predict/protonation.py), and compare:

```sh
just freeze                           # data/baseline/protonation.py
# ...edit the rules...
just round "sulfinic acids deprotonated"   # train and dev, logged to data/hillclimb_rounds.tsv
uv run ph73-predict hillclimb compare default rhea_fitted --split dev
```

A change is accepted when the combined paired difference is above zero
beyond noise (`acceptance.combined: ci`), unless a scorer listed in
`acceptance.veto` (default: `iupac_pka`) regresses beyond noise. Sealed splits
need `--unseal`, and each use is logged in `data/unseal.log`.

Other commands: `ph73-predict audit rhea SMARTS` (how Rhea treats a group),
`ph73-predict audit exp` (measured pKa per rule, needs `fetch --exp-pka`),
`ph73-predict bundle VERSION` and `zenodo-upload` (the Zenodo dataset).

## Data and licences

Everything downloaded or generated lives in `data/` (gitignored).

- Rhea and ChEBI: CC BY 4.0.
- IUPAC pKa dataset: CC BY-NC 4.0, never redistributed.
- Raw ChEMBL25/DataWarrior pKa extracts (Baltruschat & Czodrowski,
  doi:10.5281/zenodo.7884512): CC BY 4.0.

The benchmark from PR #102 is on Zenodo,
[doi:10.5281/zenodo.23324328](https://doi.org/10.5281/zenodo.23324328) (all
versions). `ph73-predict bundle` builds the next version.

Code: CC0 1.0.
