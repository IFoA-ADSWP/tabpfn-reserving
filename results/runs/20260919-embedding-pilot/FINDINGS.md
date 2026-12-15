# Embedding pilot (#23) — UNTESTED / INSUFFICIENT

**Status: UNTESTED / INSUFFICIENT.** This record covers the code and analysis path only. No 100-unit
collection run was executed in this environment because the TabPFN v3.5 weights are unavailable and
`TABPFN_TOKEN` is expired. The three existing scored rows in `scores.jsonl` are unchanged; no result or
conclusion about an embedding detector is claimed here.

## What exists

- `scripts/embedding_pilot.py` collects `knn`, `centroid` and `member` scores from one fit, resumably, and
  persists pooled per-row member-mean embeddings in `pooled_vectors.npz`.
- Vector contract: new `<unit>::train` and `<unit>::query` float32 arrays of shape
  `(n_train_rows, embedding_dim)` and `(n_query_rows, embedding_dim)`; the legacy bare `<unit>` keys for the
  three pilot rows remain readable as a flattened train-then-query concatenation using the row counts in
  `scores.jsonl`.
- `--analyse` joins `scores.jsonl` to `results/fleet/coverage.jsonl` by unit, computes the primary miss and
  one-sided above-95 outcomes from `actual` and the `lo_*`/`hi_*` bounds (never from stored `covered_*`
  flags), and reports per-score AUC with triangle-cluster bootstrap 95% CI (B=10,000, seed=20261214,
  `tabpfn_reserving.cluster` primitives), a permutation control, and a paired clustered comparison against
  the uniform AUC 0.5 baseline. It refuses (exit 2) below 100 scored units or when an outcome has no
  variation.

## Commands

```sh
# Analysis of the committed pilot rows — currently refuses because 3 < 100 (exit 2, no result)
.venv/bin/python scripts/embedding_pilot.py --analyse

# Collection once weights and a valid token are available on the host
.venv/bin/python scripts/embedding_pilot.py --limit 100

# Supported optional outputs on a 100+ unit analysis
.venv/bin/python scripts/embedding_pilot.py --analyse --json path/to/analysis.json
.venv/bin/python scripts/embedding_pilot.py --analyse --findings path/to/FINDINGS.md
```

`--json` on a refused run writes only a refusal record (`"status": "REFUSED"`), and `--findings` is written
only when the analysis clears its minimum-sample and outcome-variation gates. The real 100-unit collection
and any resulting finding remain to be produced on the host.
