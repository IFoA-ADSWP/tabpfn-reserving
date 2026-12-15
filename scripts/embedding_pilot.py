"""Can the model's own embeddings flag where its distribution is untrustworthy? (#23, pilot)

The vendor's documentation says out-of-distribution inputs are not flagged: "bucket boundaries are fixed at
training time and the model does not flag OOD inputs automatically". Our sharpest measured defect is exactly
that, and it is one-sided -- 13.8% of units have their truth above the model's own 95% upper bound against a
nominal 2.5%, while 1.5% fall below (`results/fleet/COVERAGE.md`, `results/fleet/CALIBRATION.md`).

So: does an embedding-space score for a unit's *query rows* predict whether that unit's interval misses?

**Paired by construction.** The units, anchors, features, target and fit are rebuilt exactly as
`scripts/fleet_coverage.py` builds them, and the outcome is *joined from* `results/fleet/coverage.jsonl` rather
than recomputed. So the scores are attached to the same 464 units whose coverage is already published.

Scores per unit, from one fit that already happens:
  knn       mean distance from each query row's embedding to the nearest context-row embedding
  centroid  distance between the query centroid and the context centroid
  member    spread across the ensemble members -- an epistemic-uncertainty proxy, free to collect

Vector contract (`results/runs/20260919-embedding-pilot/pooled_vectors.npz`):
  new keys  "<unit>::train" and "<unit>::query"
            float32 arrays of shape (n_train_rows, embedding_dim) and (n_query_rows, embedding_dim):
            the per-row mean over the model's ensemble members of `model.get_embeddings(...)`.
  legacy    "<unit>" (bare key), float32 1-D concatenation [train.ravel(), query.ravel()] written by the
            original pilot for the three existing scored rows. It remains readable via `unpack_unit_vectors`
            using the row counts stored in `scores.jsonl`; new rows are written in the split-key form.

Analysis (`--analyse`):
  joins scored units to the published coverage rows by unit, verifies the scored rows are a duplicate-free
  subset whose copied outcome payload agrees with the cohort, and computes the primary miss and the
  one-sided above-bound outcomes from `actual` and the `lo_*`/`hi_*` bounds (never from stored `covered_*`
  flags). Per score it reports AUC, a triangle-cluster percentile bootstrap 95% CI (B=10,000, seed=20261214,
  shared cluster draws from `tabpfn_reserving.cluster`), a permutation control that preserves the outcome
  marginal and destroys the score pairing, and a paired comparison against the uniform AUC 0.5 baseline on
  the same cluster draws. It refuses (exit 2) below 100 scored units or when an outcome has no variation.

Reads only; nothing about the model, the data or the earlier results is changed.

    python scripts/embedding_pilot.py --limit 100        # pilot: screen before estimating
    python scripts/embedding_pilot.py --analyse          # test the scores against the recorded misses

Two house rules this file is written to respect: the scores use **features only**, never the realised target
(the outcome is joined afterwards, from a file), and every interval reported carries its permutation control --
`CALIBRATION.md` records a placebo that provably could not discriminate, and this does not repeat that mistake.
Resumable: completed units are skipped.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import pathlib
import subprocess
import sys
import time

import numpy as np

_HERE = pathlib.Path(__file__).resolve().parent


def checkout_root() -> pathlib.Path:
    try:
        out = subprocess.run(
            ["git", "-C", str(_HERE), "rev-parse", "--show-toplevel"],
            capture_output=True, text=True, check=True,
        )
        return pathlib.Path(out.stdout.strip())
    except (OSError, subprocess.CalledProcessError):
        return _HERE.parent


_ROOT = checkout_root()
sys.path.insert(0, str(_ROOT / "src"))
sys.path.insert(0, str(_ROOT / "scripts"))


def _load_cluster():
    """Load `cluster.py` from this checkout without importing the TabPFN arm at module import.

    The package `__init__` eagerly imports the TabPFN arm (and therefore torch); `--analyse` must run
    without weights, torch or the model stack. The direct path still reuses #32's exact primitives.
    """
    path = _ROOT / "src" / "tabpfn_reserving" / "cluster.py"
    spec = importlib.util.spec_from_file_location("_embedding_pilot_cluster", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load cluster primitives from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_cluster = _load_cluster()
DEFAULT_RESAMPLES = _cluster.DEFAULT_RESAMPLES
DEFAULT_SEED = _cluster.DEFAULT_SEED
LEVELS = _cluster.LEVELS
CohortError = _cluster.CohortError
bootstrap_indices = _cluster.bootstrap_indices
cluster_bootstrap = _cluster.cluster_bootstrap
load_jsonl = _cluster.load_jsonl
validate_cohort = _cluster.validate_cohort

COVERAGE = pathlib.Path("results/fleet/coverage.jsonl")
FLEET = pathlib.Path("results/fleet/clrd-IncurLoss.jsonl")
OUT = pathlib.Path("results/runs/20260919-embedding-pilot")
SCORES = OUT / "scores.jsonl"
VECTORS = OUT / "pooled_vectors.npz"
COMMITTED_COVERAGE = _ROOT / "results" / "fleet" / "coverage.jsonl"
COMMITTED_FLEET = _ROOT / "results" / "fleet" / "clrd-IncurLoss.jsonl"

SCORE_NAMES = ("knn", "centroid", "member")
MIN_UNITS = 100
DEFAULT_LEVEL = 95
DEFAULT_N_PERM = 2000


class AnalysisRefusal(ValueError):
    """The scored input cannot support the analysis; the CLI exits 2 without a result."""


# ---------------------------------------------------------------------------------------------
# Vector contract
# ---------------------------------------------------------------------------------------------

def _validate_embedding_pair(Etr: np.ndarray, Eq: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    Etr = np.asarray(Etr)
    Eq = np.asarray(Eq)
    if Etr.ndim != 3 or Eq.ndim != 3:
        raise ValueError(
            "embeddings must be (members, rows, dim) arrays; "
            f"got train {Etr.shape} and query {Eq.shape}"
        )
    if Etr.shape[0] != Eq.shape[0]:
        raise ValueError(f"train/query member counts differ: {Etr.shape[0]} vs {Eq.shape[0]}")
    if Etr.shape[2] != Eq.shape[2]:
        raise ValueError(f"train/query embedding dimensions differ: {Etr.shape[2]} vs {Eq.shape[2]}")
    if Etr.shape[0] == 0 or Etr.shape[1] == 0 or Eq.shape[1] == 0 or Etr.shape[2] == 0:
        raise ValueError(f"empty embedding array: train {Etr.shape}, query {Eq.shape}")
    return Etr, Eq


def vector_keys(unit: str) -> tuple[str, str]:
    """Keys for a unit's pooled per-row member-mean train and query embeddings."""
    return f"{unit}::train", f"{unit}::query"


def pack_vectors(unit: str, Etr: np.ndarray, Eq: np.ndarray) -> dict[str, np.ndarray]:
    """Pool across ensemble members, preserving rows: (n_rows, embedding_dim) float32 per split."""
    Etr, Eq = _validate_embedding_pair(Etr, Eq)
    train_key, query_key = vector_keys(unit)
    return {
        train_key: Etr.mean(axis=0).astype(np.float32),
        query_key: Eq.mean(axis=0).astype(np.float32),
    }


def unpack_unit_vectors(
    archive: dict | np.lib.npyio.NpzFile,
    unit: str,
    n_train_rows: int | None = None,
    n_query_rows: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Read the split-key contract, falling back to the legacy flattened bare key.

    The legacy key has no shape metadata of its own, so recovering its two row blocks requires the
    `n_train_rows` and `n_query_rows` recorded beside the unit in `scores.jsonl`.
    """
    train_key, query_key = vector_keys(unit)
    keys = set(archive.files) if hasattr(archive, "files") else set(archive)
    if train_key in keys and query_key in keys:
        train = np.asarray(archive[train_key], dtype=np.float32)
        query = np.asarray(archive[query_key], dtype=np.float32)
        if train.ndim != 2 or query.ndim != 2 or train.shape[1] != query.shape[1]:
            raise ValueError(
                f"vector contract broken for {unit!r}: train {train.shape}, query {query.shape}"
            )
        return train, query
    if unit in keys:
        flat = np.asarray(archive[unit], dtype=np.float32)
        if flat.ndim != 1:
            raise ValueError(f"legacy vector for {unit!r} must be 1-D, got {flat.shape}")
        if n_train_rows is None or n_query_rows is None:
            raise ValueError(
                f"legacy vector for {unit!r} needs n_train_rows and n_query_rows from scores.jsonl"
            )
        n_total = int(n_train_rows) + int(n_query_rows)
        if n_total <= 0 or flat.size % n_total != 0:
            raise ValueError(
                f"legacy vector for {unit!r} has {flat.size} floats, not divisible into "
                f"{n_train_rows}+{n_query_rows} rows of a single embedding width"
            )
        dim = flat.size // n_total
        train = flat[: int(n_train_rows) * dim].reshape(int(n_train_rows), dim)
        query = flat[int(n_train_rows) * dim:].reshape(int(n_query_rows), dim)
        return train, query
    raise KeyError(f"no pooled vector stored for unit {unit!r}")


def save_vectors(vectors: dict[str, np.ndarray], path: pathlib.Path = VECTORS) -> None:
    """Atomic compressed-NPZ write so a crash cannot leave a half-written archive."""
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    with tmp.open("wb") as fh:
        np.savez_compressed(fh, **vectors)
    tmp.replace(path)


# ---------------------------------------------------------------------------------------------
# Collection
# ---------------------------------------------------------------------------------------------

def unit_scores(Etr: np.ndarray, Eq: np.ndarray) -> dict:
    """Etr, Eq: (members, rows, dim). Standardise on the context, then measure distance."""
    Etr, Eq = _validate_embedding_pair(Etr, Eq)
    tr, q = Etr.mean(axis=0), Eq.mean(axis=0)
    mu, sd = tr.mean(axis=0), tr.std(axis=0) + 1e-6
    tr_s, q_s = (tr - mu) / sd, (q - mu) / sd
    dist = np.linalg.norm(q_s[:, None, :] - tr_s[None, :, :], axis=-1)      # (n_q, n_tr)
    return {
        "knn": float(dist.min(axis=1).mean()),
        "centroid": float(np.linalg.norm(q_s.mean(axis=0) - tr_s.mean(axis=0))),
        "member": float(Eq.std(axis=0).mean()),
        "n_train_rows": int(Etr.shape[1]), "n_query_rows": int(Eq.shape[1]),
    }


def collect(limit: int) -> int:
    from tabpfn_reserving import arm
    from tabpfn_reserving.triangle import (
        Triangle,
        direct_predict_rows,
        direct_training_rows,
        target_ages,
    )
    OUT.mkdir(parents=True, exist_ok=True)
    outcomes = {}
    for line in COVERAGE.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            outcomes[r["unit"]] = r
    done = set()
    if SCORES.exists():
        for line in SCORES.read_text().splitlines():
            if line.strip():
                done.add(json.loads(line)["unit"])
    print(f"embedding pilot: {len(outcomes)} recorded coverage units, {len(done)} already scored")

    # Lazy fleet access: the 775-triangle clrd sample is large. Materialising every triangle
    # sub-object at collection start doubles peak memory and killed the 2 GB pilot container on
    # 2026-12-15 before the first unit. Load only the triangle a unit names, by its #i index.
    import chainladder as cl

    sample = cl.load_sample("clrd")
    vectors: dict[str, np.ndarray] = {}
    if VECTORS.exists():
        with np.load(VECTORS, allow_pickle=False) as archive:
            vectors = {key: archive[key] for key in archive.files}
    missing_vectors = [unit for unit in done if not any(k in vectors for k in vector_keys(unit))
                       and unit not in vectors]
    if missing_vectors:
        print(f"    WARNING: {len(missing_vectors)} scored row(s) have no stored vector: "
              f"{missing_vectors[:3]}")

    todo = [u for u in outcomes if u not in done]
    if limit:
        todo = todo[:limit]
    n, t0 = 0, time.time()
    with SCORES.open("a") as fh:
        for unit in todo:
            try:
                column, k, name = unit.split("|")
                anchor = int(k.split("=")[1])
                sub = sample.iloc[int(name.rsplit("#", 1)[1])]
                tri = Triangle.load(sub, column=column).trim()
                train = list(range(2, max(3, anchor)))
                X, y = direct_training_rows(tri, train, target="delta", known_until=anchor)
                if len(y) < 5:
                    continue
                model = arm.make_model("local")
                model.fit(X, y)
                gf = tri.global_factors(tri.known(anchor))
                Xq, _ = direct_predict_rows(tri, anchor, gf, target_ages(tri.n, "backtest"))
                Etr = model.get_embeddings(X, data_source="train")
                Eq = model.get_embeddings(Xq, data_source="test")
                scores = unit_scores(Etr, Eq)
                packed = pack_vectors(unit, Etr, Eq)
            except Exception as exc:  # noqa: BLE001 -- one unit must not stop the pilot
                print(f"    skipped {unit}: {type(exc).__name__}: {exc}")
                continue
            # Persist the vector before appending the score row: a crash can then leave an extra
            # resumable vector, never a scored row whose vector is missing.
            vectors.update(packed)
            save_vectors(vectors, VECTORS)
            rec = {"unit": unit, "triangle": name, "anchor": anchor,
                   "horizon": int(tri.n - 1 - anchor), **scores}
            # the outcomes, joined from the published coverage run -- never recomputed here
            for key in ("actual", "point", "median", "chainladder"):
                rec[key] = float(outcomes[unit][key])
            for key in ("covered_50", "covered_75", "covered_90", "covered_95"):
                rec[key] = bool(outcomes[unit][key])
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            n += 1
            if n % 10 == 0:
                print(f"  {n} scored | {(time.time() - t0) / 60:.1f} min | {name[:34]} k={anchor}")
    if vectors:
        save_vectors(vectors, VECTORS)
    print(f"\nscored {n} units in {(time.time() - t0) / 60:.1f} min -> {SCORES}")
    return 0


# ---------------------------------------------------------------------------------------------
# Analysis statistics
# ---------------------------------------------------------------------------------------------

def auc(x: np.ndarray, y: np.ndarray) -> float:
    """P(score of a missed unit > score of a covered unit) -- rank-based, no shape assumed."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y)
    if x.shape != y.shape:
        raise ValueError(f"score and outcome lengths differ: {x.shape} vs {y.shape}")
    pos, neg = x[y == 1], x[y == 0]
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    return float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())


def paired_uniform_baseline(estimate: float, replicates: np.ndarray, alpha: float = 0.05) -> dict:
    """Paired clustered interval for AUC - 0.5 on the same cluster draws."""
    reps = np.asarray(replicates, dtype=float)
    reps = reps[np.isfinite(reps)]
    if reps.size == 0:
        raise AnalysisRefusal("no valid cluster resamples for the baseline comparison")
    delta_reps = reps - 0.5
    lo, hi = np.percentile(delta_reps, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {
        "baseline_auc": 0.5,
        "delta": float(estimate - 0.5),
        "delta_cluster_ci95": [float(lo), float(hi)],
        "paired": True,
        "excludes_zero": bool(lo > 0.0 or hi < 0.0),
        "n_valid_resamples": int(reps.size),
    }


def _cluster_bootstrap_weights(indices: np.ndarray, n_clusters: int) -> np.ndarray:
    counts = np.array([np.bincount(row, minlength=n_clusters) for row in indices], dtype=float)
    return counts


def cluster_bootstrap_auc(
    x: np.ndarray,
    y: np.ndarray,
    clusters,
    *,
    n_resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
    alpha: float = 0.05,
    indices: np.ndarray | None = None,
) -> dict:
    """Triangle-cluster percentile bootstrap for AUC.

    Whole clusters are sampled with replacement; every unit of a sampled triangle enters with the number of
    times its triangle was drawn (the same weighted-pair identity as the unweighted AUC). Cluster draws are
    `tabpfn_reserving.cluster.bootstrap_indices`, so they can be shared with every other statistic in a run.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y)
    labels = np.asarray(clusters, dtype=object)
    if len(x) != len(y) or len(x) != len(labels):
        raise ValueError("scores, outcomes and clusters must have the same length")
    if len(x) == 0 or not np.isfinite(x).all():
        raise ValueError("scores must be non-empty and finite")
    if not np.isin(y, (0, 1)).all():
        raise ValueError("outcomes must be binary 0/1")
    if y.sum() == 0 or y.sum() == len(y):
        raise ValueError("outcome has no variation; AUC is undefined")

    keys = sorted(set(labels.tolist()))
    k = len(keys)
    if k < 2:
        raise AnalysisRefusal("triangle-cluster bootstrap requires at least two triangles")
    if indices is None:
        indices = bootstrap_indices(k, n_resamples, seed)
    else:
        indices = np.asarray(indices)
        if indices.ndim != 2 or indices.shape[1] != k:
            raise ValueError(f"indices must have shape (B, {k}), got {indices.shape}")

    c_map = {key: i for i, key in enumerate(keys)}
    codes = np.array([c_map[label] for label in labels], dtype=int)
    counts = _cluster_bootstrap_weights(indices, k)
    weights = counts[:, codes]                                             # (B, n_units)

    # Sort by score once; equal-score groups are contiguous and share the tie half-credit.
    order = np.argsort(x, kind="mergesort")
    xs, ys = x[order], y[order]
    starts = np.array([0] + list(np.flatnonzero(np.diff(xs) != 0) + 1), dtype=int)
    w_sorted = weights[:, order]
    w_pos = w_sorted * (ys == 1)[None, :]
    w_neg = w_sorted * (ys == 0)[None, :]
    pos_group = np.add.reduceat(w_pos, starts, axis=1)
    neg_group = np.add.reduceat(w_neg, starts, axis=1)
    below_neg = np.zeros_like(neg_group)
    if neg_group.shape[1] > 1:
        below_neg[:, 1:] = np.cumsum(neg_group[:, :-1], axis=1)
    numerator = (pos_group * (below_neg + 0.5 * neg_group)).sum(axis=1)
    denominator = w_pos.sum(axis=1) * w_neg.sum(axis=1)
    replicates = np.full(denominator.shape[0], np.nan)
    valid = denominator > 0
    replicates[valid] = numerator[valid] / denominator[valid]
    valid_reps = replicates[valid]
    if valid_reps.size == 0:
        raise AnalysisRefusal("no cluster bootstrap resample contained both outcome classes")

    lo, hi = np.percentile(valid_reps, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    estimate = auc(x, y)
    baseline = paired_uniform_baseline(estimate, valid_reps, alpha=alpha)
    return {
        "estimate": float(estimate),
        "n_units": int(len(x)),
        "n_clusters": int(k),
        "n_resamples": int(indices.shape[0]),
        "n_valid_resamples": int(valid_reps.size),
        "bootstrap_se": float(valid_reps.std(ddof=1)) if valid_reps.size > 1 else float("nan"),
        "cluster_ci_low": float(lo),
        "cluster_ci_high": float(hi),
        "cluster_width": float(hi - lo),
        "replicates": replicates,
        "valid_replicates": valid_reps,
        **baseline,
    }


def permutation_control(
    x: np.ndarray,
    y: np.ndarray,
    *,
    n_perm: int = DEFAULT_N_PERM,
    seed: int = DEFAULT_SEED,
    alpha: float = 0.05,
) -> dict:
    """Permutation null for AUC: shuffle scores across units, preserving the outcome marginal.

    Because units keep their outcomes and cluster labels while score labels are permuted, any association
    between score and outcome is destroyed while the marginal outcome rate is unchanged.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y)
    if len(x) != len(y):
        raise ValueError("scores and outcomes must have the same length")
    observed = auc(x, y)
    if not np.isfinite(observed):
        raise ValueError("outcome has no variation; AUC is undefined")
    rng = np.random.default_rng(seed)
    null = np.empty(int(n_perm), dtype=float)
    for i in range(int(n_perm)):
        null[i] = auc(rng.permutation(x), y)
    lo, hi = np.percentile(null, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    extreme = int(np.sum(np.abs(null - 0.5) >= abs(observed - 0.5)))
    return {
        "estimate": float(observed),
        "n_perm": int(n_perm),
        "seed": int(seed),
        "null_mean": float(null.mean()),
        "null_sd": float(null.std(ddof=1)) if null.size > 1 else float("nan"),
        "null_ci95": [float(lo), float(hi)],
        "p_value": float((extreme + 1) / (int(n_perm) + 1)),
        "replicates": null,
    }


# ---------------------------------------------------------------------------------------------
# Analysis input validation and report
# ---------------------------------------------------------------------------------------------

def _close(a: float, b: float) -> bool:
    return bool(np.isclose(float(a), float(b), rtol=1e-12, atol=1e-9))


def _validate_scored_rows(
    score_rows: list[dict],
    coverage_rows: list[dict],
    level: int,
) -> list[tuple[str, dict, dict]]:
    if not score_rows:
        raise AnalysisRefusal(f"no scored units found; at least {MIN_UNITS} are required")

    cov_by_unit: dict[str, dict] = {}
    required_cov = ["unit", "triangle", "actual", f"lo_{level}", f"hi_{level}"]
    for row in coverage_rows:
        unit = row.get("unit")
        if not unit:
            raise AnalysisRefusal("coverage row is missing its unit identifier")
        if unit in cov_by_unit:
            raise AnalysisRefusal(f"duplicate coverage unit {unit!r}")
        missing = [key for key in required_cov if key not in row]
        if missing:
            raise AnalysisRefusal(f"coverage row {unit!r} lacks fields {missing}")
        actual = float(row["actual"])
        lo, hi = float(row[f"lo_{level}"]), float(row[f"hi_{level}"])
        if not (np.isfinite(actual) and np.isfinite(lo) and np.isfinite(hi)):
            raise AnalysisRefusal(f"coverage row {unit!r} has non-finite outcome or bounds")
        if lo > hi:
            raise AnalysisRefusal(f"coverage row {unit!r} has inverted bounds at {level}%: [{lo}, {hi}]")
        cov_by_unit[unit] = row

    table: list[tuple[str, dict, dict]] = []
    seen: set[str] = set()
    for row in score_rows:
        unit = row.get("unit")
        if not unit:
            raise AnalysisRefusal("scored row is missing its unit identifier")
        if unit in seen:
            raise AnalysisRefusal(f"duplicate scored unit {unit!r}")
        seen.add(unit)
        if unit not in cov_by_unit:
            raise AnalysisRefusal(f"scored unit {unit!r} is not in the frozen cohort")
        cov = cov_by_unit[unit]

        # The scored rows copy some outcomes for convenience; any disagreement with the published cohort is
        # a wrong outcome and must stop the run rather than silently choosing one side.
        for key in ("triangle", "anchor", "horizon"):
            if key in row and key in cov and row[key] != cov[key]:
                raise AnalysisRefusal(
                    f"wrong outcome for scored unit {unit!r}: {key}={row[key]!r} does not match "
                    f"the cohort value {cov[key]!r}"
                )
        for key in ("actual", "point", "median", "chainladder"):
            if key in row and key in cov and not _close(row[key], cov[key]):
                raise AnalysisRefusal(
                    f"wrong outcome for scored unit {unit!r}: stored {key}={row[key]!r} disagrees with "
                    f"the cohort value {cov[key]!r}"
                )
        for key in (f"lo_{level}", f"hi_{level}"):
            if key in row and key in cov and not _close(row[key], cov[key]):
                raise AnalysisRefusal(
                    f"wrong outcome for scored unit {unit!r}: stored {key}={row[key]!r} disagrees with "
                    f"the cohort value {cov[key]!r}"
                )
        for name in SCORE_NAMES:
            if name not in row:
                raise AnalysisRefusal(f"scored unit {unit!r} lacks score {name!r}")
            value = float(row[name])
            if not np.isfinite(value):
                raise AnalysisRefusal(f"scored unit {unit!r} has non-finite {name} score")
        table.append((unit, row, cov))
    return table


def outcomes_from_bounds(
    coverage_rows: list[dict],
    level: int = DEFAULT_LEVEL,
) -> dict[str, np.ndarray]:
    """Primary miss and one-sided above-bound outcome computed only from actual and bounds."""
    actual = np.array([float(row["actual"]) for row in coverage_rows])
    lo = np.array([float(row[f"lo_{level}"]) for row in coverage_rows])
    hi = np.array([float(row[f"hi_{level}"]) for row in coverage_rows])
    above = actual > hi
    below = actual < lo
    return {
        "miss": (above | below).astype(int),
        "above": above.astype(int),
        "below": below.astype(int),
        "clusters": np.array([str(row["triangle"]) for row in coverage_rows], dtype=object),
    }


def _rate_summary(name: str, definition: str, outcome: np.ndarray, clusters, **kwargs) -> dict:
    result = cluster_bootstrap(outcome.astype(float), clusters, **kwargs)
    return {
        "outcome": name,
        "definition": definition,
        "count": int(outcome.sum()),
        "n_units": int(result["n_units"]),
        "n_clusters": int(result["n_clusters"]),
        "rate": float(result["estimate"]),
        "cluster_ci95": [float(result["cluster_ci_low"]), float(result["cluster_ci_high"])],
        "bootstrap_se": float(result["bootstrap_se"]),
        "icc": float(result["icc"]),
        "design_effect": float(result["design_effect"]),
        "design_effect_anova": float(result["design_effect_anova"]),
        "m0": float(result["m0"]),
    }


def _auc_summary(boot: dict, perm: dict) -> dict:
    return {
        "auc": float(boot["estimate"]),
        "cluster_ci95": [float(boot["cluster_ci_low"]), float(boot["cluster_ci_high"])],
        "bootstrap_se": float(boot["bootstrap_se"]),
        "cluster_width": float(boot["cluster_width"]),
        "n_valid_resamples": int(boot["n_valid_resamples"]),
        "permutation": {
            "p_value": float(perm["p_value"]),
            "null_mean": float(perm["null_mean"]),
            "null_sd": float(perm["null_sd"]),
            "null_ci95": list(perm["null_ci95"]),
            "n_perm": int(perm["n_perm"]),
            "seed": int(perm["seed"]),
        },
        "uniform_baseline": {
            "baseline_auc": float(boot["baseline_auc"]),
            "delta": float(boot["delta"]),
            "delta_cluster_ci95": list(boot["delta_cluster_ci95"]),
            "paired": bool(boot["paired"]),
            "excludes_zero": bool(boot["excludes_zero"]),
            "n_valid_resamples": int(boot["n_valid_resamples"]),
        },
    }


def analyse_rows(
    score_rows: list[dict],
    coverage_rows: list[dict],
    *,
    level: int = DEFAULT_LEVEL,
    n_perm: int = DEFAULT_N_PERM,
    seed: int = DEFAULT_SEED,
    n_resamples: int = DEFAULT_RESAMPLES,
    min_units: int = MIN_UNITS,
    alpha: float = 0.05,
) -> dict:
    if level not in LEVELS:
        raise AnalysisRefusal(f"level {level}% is not one of the recorded coverage levels {LEVELS}")
    table = _validate_scored_rows(score_rows, coverage_rows, level)
    n_units = len(table)
    if n_units < min_units:
        raise AnalysisRefusal(
            f"only {n_units} scored unit(s); the minimum sample for analysis is {min_units}. "
            "No analysis was produced."
        )

    cov_rows = [cov for _, _, cov in table]
    outcomes = outcomes_from_bounds(cov_rows, level)
    clusters = outcomes["clusters"]
    n_clusters = len(set(clusters.tolist()))
    if n_clusters < 2:
        raise AnalysisRefusal(
            f"only {n_clusters} triangle(s) represented; triangle-cluster bootstrap requires at least two"
        )

    miss = outcomes["miss"]
    above = outcomes["above"]
    if miss.sum() == 0 or miss.sum() == n_units:
        raise AnalysisRefusal(
            f"primary outcome (miss at {level}%) has no variation: {int(miss.sum())} of {n_units} "
            "units miss. No analysis was produced."
        )
    if above.sum() == 0 or above.sum() == n_units:
        raise AnalysisRefusal(
            f"one-sided above-{level} outcome has no variation: {int(above.sum())} of {n_units} "
            "units sit above the upper bound. No analysis was produced."
        )

    cluster_keys = sorted(set(clusters.tolist()))
    indices = bootstrap_indices(len(cluster_keys), n_resamples, seed)
    shared = {"n_resamples": n_resamples, "seed": seed, "alpha": alpha, "indices": indices}

    miss_def = f"not (lo_{level} <= actual <= hi_{level}), computed from bounds"
    above_def = f"actual > hi_{level}, computed from bounds"
    outcome_report = {
        "miss": _rate_summary("miss", miss_def, miss, clusters, **shared),
        "above": _rate_summary("above", above_def, above, clusters, **shared),
        "below_count": int(outcomes["below"].sum()),
        "below_rate": float(outcomes["below"].mean()),
    }

    score_report: dict[str, dict] = {}
    for name in SCORE_NAMES:
        x = np.array([float(row[name]) for _, row, _ in table])
        score_report[name] = {}
        for outcome_name, y in (("miss", miss), ("above", above)):
            boot = cluster_bootstrap_auc(
                x, y, clusters, n_resamples=n_resamples, seed=seed, alpha=alpha, indices=indices
            )
            perm = permutation_control(x, y, n_perm=n_perm, seed=seed, alpha=alpha)
            score_report[name][outcome_name] = _auc_summary(boot, perm)

    return {
        "issue": 23,
        "status": "ANALYSED",
        "level": int(level),
        "n_units": int(n_units),
        "n_clusters": int(n_clusters),
        "min_units": int(min_units),
        "n_resamples": int(n_resamples),
        "n_perm": int(n_perm),
        "seed": int(seed),
        "alpha": float(alpha),
        "outcomes": outcome_report,
        "scores": score_report,
    }


def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _format_report(report: dict) -> str:
    lines = [
        f"=== embedding pilot analysis: {report['n_units']} units in {report['n_clusters']} triangles "
        f"(level {report['level']}%, B={report['n_resamples']}, seed={report['seed']}) ==="
    ]
    for key in ("miss", "above"):
        o = report["outcomes"][key]
        lo, hi = o["cluster_ci95"]
        lines.append(
            f"outcome {key:<6} ({o['definition']}): {o['count']}/{o['n_units']} = "
            f"{100 * o['rate']:.1f}%   cluster 95% CI [{100 * lo:.1f}%, {100 * hi:.1f}%]   "
            f"ICC {o['icc']:.3f}   deff {o['design_effect']:.3f}"
        )
    lines.append("")
    lines.append(
        f"{'score':<9} {'outcome':<7} {'AUC':>6}  {'cluster 95% CI':>19}  "
        f"{'perm 95% null':>17} {'p_perm':>7}  {'paired delta vs 0.5 (cluster 95% CI)':>38}"
    )
    for name in SCORE_NAMES:
        for outcome_name in ("miss", "above"):
            s = report["scores"][name][outcome_name]
            lo, hi = s["cluster_ci95"]
            plo, phi = s["permutation"]["null_ci95"]
            dlo, dhi = s["uniform_baseline"]["delta_cluster_ci95"]
            lines.append(
                f"{name:<9} {outcome_name:<7} {s['auc']:>6.3f}  [{lo:>6.3f}, {hi:>6.3f}]  "
                f"[{plo:>6.3f}, {phi:>6.3f}] {s['permutation']['p_value']:>7.3f}  "
                f"{s['uniform_baseline']['delta']:>+7.3f} [{dlo:>+6.3f}, {dhi:>+6.3f}]"
            )
    lines.append("")
    lines.append(
        "AUC 0.5 = no signal. The permutation control preserves the outcome marginal and destroys the "
        "score pairing; the paired baseline compares against AUC 0.5 using the same cluster draws."
    )
    return "\n".join(lines)


def _write_json(path: pathlib.Path, payload: dict) -> None:
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonable(payload), indent=2) + "\n")


def _write_findings(path: pathlib.Path, report: dict) -> None:
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Embedding pilot (#23) — analysis record",
        "",
        f"Scored units: {report['n_units']} in {report['n_clusters']} triangles; "
        f"level {report['level']}%; B={report['n_resamples']}; seed={report['seed']}.",
        "",
        "Outcomes computed from `actual` and the recorded `lo_*`/`hi_*` bounds (not stored flags).",
        "",
        "| score | outcome | AUC | cluster 95% CI | permutation p | paired delta vs 0.5 | paired delta cluster 95% CI |",
        "|---|---|---|---|---|---|---|",
    ]
    for name in SCORE_NAMES:
        for outcome_name in ("miss", "above"):
            s = report["scores"][name][outcome_name]
            lo, hi = s["cluster_ci95"]
            dlo, dhi = s["uniform_baseline"]["delta_cluster_ci95"]
            lines.append(
                f"| {name} | {outcome_name} | {s['auc']:.3f} | [{lo:.3f}, {hi:.3f}] | "
                f"{s['permutation']['p_value']:.3f} | {s['uniform_baseline']['delta']:+.3f} | "
                f"[{dlo:+.3f}, {dhi:+.3f}] |"
            )
    lines.append("")
    lines.append(
        "Generated only because the analysis passed its minimum-sample and outcome-variation gates; "
        "read the permutation control and paired clustered interval before treating any AUC as a signal."
    )
    path.write_text("\n".join(lines) + "\n")


def analyse(
    level: int = DEFAULT_LEVEL,
    n_perm: int = DEFAULT_N_PERM,
    seed: int = DEFAULT_SEED,
    *,
    n_resamples: int = DEFAULT_RESAMPLES,
    min_units: int = MIN_UNITS,
    scores_path=None,
    coverage_path=None,
    fleet_path=None,
    json_out=None,
    findings_out=None,
) -> int:
    scores_path = SCORES if scores_path is None else pathlib.Path(scores_path)
    coverage_path = COVERAGE if coverage_path is None else pathlib.Path(coverage_path)
    fleet_path = FLEET if fleet_path is None else pathlib.Path(fleet_path)
    try:
        if not pathlib.Path(scores_path).exists():
            raise AnalysisRefusal(f"nothing scored yet ({scores_path}); run the collect step first")
        if not pathlib.Path(coverage_path).exists():
            raise AnalysisRefusal(f"coverage file not found: {coverage_path}")
        score_rows = load_jsonl(scores_path)
        coverage_rows = load_jsonl(coverage_path)

        # On the committed frozen cohort, reuse #32's validator; custom analysis fixtures carry their
        # own structural checks in analyse_rows and need not be the 464-unit cohort.
        on_committed_cohort = pathlib.Path(coverage_path).resolve() == COMMITTED_COVERAGE.resolve()
        if on_committed_cohort and pathlib.Path(fleet_path).exists():
            try:
                validate_cohort(coverage_rows, load_jsonl(fleet_path))
            except CohortError as exc:
                raise AnalysisRefusal(f"frozen cohort validation failed: {exc}") from exc

        report = analyse_rows(
            score_rows, coverage_rows, level=level, n_perm=n_perm, seed=seed,
            n_resamples=n_resamples, min_units=min_units,
        )
    except AnalysisRefusal as exc:
        print(f"REFUSED: {exc}")
        if json_out is not None:
            _write_json(json_out, {"issue": 23, "status": "REFUSED", "reason": str(exc)})
        return 2

    print(_format_report(report))
    if json_out is not None:
        _write_json(json_out, report)
    if findings_out is not None:
        _write_findings(findings_out, report)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--analyse", action="store_true")
    ap.add_argument("--level", type=int, default=DEFAULT_LEVEL)
    ap.add_argument("--n-perm", type=int, default=DEFAULT_N_PERM)
    ap.add_argument("--resamples", type=int, default=DEFAULT_RESAMPLES)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--min-units", type=int, default=MIN_UNITS)
    ap.add_argument("--scores", type=pathlib.Path, default=None)
    ap.add_argument("--coverage", type=pathlib.Path, default=None)
    ap.add_argument("--fleet", type=pathlib.Path, default=None)
    ap.add_argument("--json", dest="json_out", type=pathlib.Path, default=None)
    ap.add_argument("--findings", dest="findings_out", type=pathlib.Path, default=None)
    args = ap.parse_args()
    if args.analyse:
        return analyse(
            args.level, args.n_perm, args.seed,
            n_resamples=args.resamples, min_units=args.min_units,
            scores_path=args.scores, coverage_path=args.coverage, fleet_path=args.fleet,
            json_out=args.json_out, findings_out=args.findings_out,
        )
    return collect(args.limit)


if __name__ == "__main__":
    raise SystemExit(main())
