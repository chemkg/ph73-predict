# pH 7.3 major-microspecies benchmark, version {version}

Predictions of the major protonation state at pH 7.3 for ChEBI compounds,
paired with Rhea's `chebi_pH7_3_mapping.tsv`, plus the reaction data used by
the reaction-based scorers. Built with chemkg/ph73-predict at commit
`{commit}` from Rhea release {rhea_release} and the ChEBI snapshot
distributed with it. Background: the ph73-predict README.

Earlier versions (built in chemkg/chemrof PR #102) are under the concept DOI
https://doi.org/10.5281/zenodo.23324328.

## Files

| file | rows | contents |
|---|---|---|
| `benchmark.parquet` | {benchmark:,} | Rhea mapping rows with usable structures ({changed:,} changed), split, and each predictor's call ({predictors}) |
| `reaction_breakage.parquet` | {breakage:,} | per Rhea participant: reactions involved, whether the default prediction would unbalance them |
| `rhea_atom_maps.parquet` | | atom-mapped Rhea reactions (source: rhea or rxnmapper) |
| `chebi_structures.parquet` | {chebi_structures:,} | ChEBI SMILES used (from the molfiles) |
| `rhea_chebi_pH7_3_mapping.tsv.gz` | | the exact Rhea file used |
| `SHA256SUMS` | | checksums |

IUPAC-derived data is not included (CC BY-NC 4.0).

## Caveat

Every changed row of Rhea's mapping is computed (reportedly with ChemAxon).
Agreement with it is agreement with ChemAxon, not with measured chemistry.

## Licence

CC BY 4.0, derived from ChEBI and Rhea (both CC BY 4.0); please cite them.
