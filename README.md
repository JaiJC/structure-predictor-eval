# structure-predictor-eval

Reproducible, model-agnostic evaluation harness for biomolecular structure predictors. Ships with a Chai-1 adapter (one Snakemake rule); swap that rule to benchmark any other model.

**Question it answers:** on protein-ligand complexes released *after* a model's training cutoff, where does the model actually fail, and how much does confidence-ranking leave on the table?

## What it does
1. `select_targets` samples post-cutoff protein-ligand entries from RCSB (resolution, size, ligand filters in `config.yaml`; seeded, so the set is reproducible).
2. `prepare` writes model inputs + downloads reference mmCIF.
3. `predict` runs the model (5 samples/target).
4. `score` computes, per sample: all-atom lDDT, interface lDDT (cross-chain pairs only), CA RMSD, pocket-aligned ligand RMSD (success = < 2 A), coverage.
5. `report` writes one self-contained HTML: headline success rate, **model-ranked top-1 vs best-of-N oracle** (the ranking gap), breakdowns by ligand size and release year, and the 10 worst targets.

Metrics are plain numpy (`structpred_eval/metrics.py`) and unit-tested against known invariants (rigid-transform invariance, no reflections, noise monotonicity, interface-only masking).

## Run
```bash
pip install -e ".[predict,test]"
pytest -q                                   # metrics + end-to-end on synthetic structures
snakemake select_targets --cores 1          # needs network (RCSB)
snakemake --cores 8 --resources gpu=1       # needs a GPU for chai-lab
open results/report.html
```
Set `release_after` in `config.yaml` to a date after the model's training cutoff (verify against the model's technical report).

## Honest limitations
- Ligand matching is by atom name when possible; otherwise element-constrained Hungarian (ignores bond graph). That can only *under*-estimate RMSD for symmetric ligands; affected targets are counted in the report.
- Ligand success is pocket-aligned heavy-atom RMSD < 2 A, not PoseBusters' full validity checks. Next step: add PoseBusters checks (clashes, bond geometry) as a second column.
- Post-cutoff release date does not guarantee novelty (close homologs/ligands may be in training data). Next step: add sequence-identity and ligand-similarity strata against the training set.
- Target selection (`select_targets.py`) and the `chai-lab fold` CLI flags in the Snakefile were written against the public RCSB and chai-lab interfaces; confirm flags against your installed chai-lab version.

## Results
Filled by `results/report.html` after a run. See `results/` (not pre-populated on purpose: no fabricated numbers).
