"""P2a (#43): read-only target-availability count for a paid-development hurdle.

Compares three target views on the frozen 464-unit / 257-triangle cohort using the same
`regular_block()` window and anchors as the recorded `IncurLoss` fleet:

* `cell_known`  — per-cell development-to-development increments of `CumPaidLoss` observable at the anchor
* `cell_future` — per-cell future increments on the held-out target diagonal
* `origin_future` — one future paid-development amount per origin: P[a,n-1-a] - P[a,k-a]
* `origin_train` — direct-arm origin training rows: training anchor k' and origin a<=k' with target age k-a,
  amount P[a,k-a] - P[a,k'-a] (base cell must be finite and positive, matching direct_training_rows)

No model is fitted, no API is called, and no GPU is used. The script writes its log and JSON under an
output directory. All counts use the `CumPaidLoss` values sliced to the `IncurLoss` triangle window; do NOT
trim `CumPaidLoss` separately — it changes triangle size for 69 frozen units.

    .venv/bin/python scripts/paid_hurdle_target_count.py --out-dir results/runs/<id>_paid-hurdle-target-count
"""
from __future__ import annotations

import argparse
import collections
import importlib.metadata as metadata
import json
import pathlib
import platform
import subprocess
import sys
import time

import numpy as np

_HERE = pathlib.Path(__file__).resolve().parent
_ROOT = _HERE.parent
sys.path.insert(0, str(_ROOT / "src"))

from tabpfn_reserving.triangle import Triangle  # noqa: E402


def block_of(sample, idx: int):
    raw = Triangle.load(sample.iloc[idx], column="IncurLoss")
    block = raw.regular_block()
    if block is None:
        raise ValueError("IncurLoss has no regular block")
    start, size = block
    paid = Triangle.load(sample.iloc[idx], column="CumPaidLoss").values[start:start + size, :size].astype(float)
    return start, size, paid


def stats(values) -> dict:
    arr = np.asarray(values, dtype=float)
    n = int(arr.size)
    if n == 0:
        return {"n": 0, "pos": 0, "zero": 0, "neg": 0, "nonpos": 0,
                "zero_rate": None, "neg_rate": None, "pos_rate": None, "nonpos_rate": None}
    return {
        "n": n,
        "pos": int((arr > 0).sum()),
        "zero": int((arr == 0).sum()),
        "neg": int((arr < 0).sum()),
        "nonpos": int((arr <= 0).sum()),
        "zero_rate": float((arr == 0).mean()),
        "neg_rate": float((arr < 0).mean()),
        "pos_rate": float((arr > 0).mean()),
        "nonpos_rate": float((arr <= 0).mean()),
    }


def positive_quantiles(values) -> dict | None:
    arr = np.asarray(values, dtype=float)
    pos = arr[arr > 0]
    if pos.size == 0:
        return None
    qs = [0, 1, 5, 10, 25, 50, 75, 90, 95, 99, 100]
    return {"n": int(pos.size), "mean": float(pos.mean()),
            "quantiles": {f"p{q}": float(np.percentile(pos, q)) for q in qs}}


def package_versions() -> dict:
    out = {}
    for name in ("tabpfn", "chainladder", "numpy", "pandas"):
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


def git_revision() -> str:
    try:
        return subprocess.run(["git", "-C", str(_ROOT), "rev-parse", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return ""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--coverage", type=pathlib.Path, default=pathlib.Path("results/fleet/coverage.jsonl"))
    ap.add_argument("--out-dir", type=pathlib.Path, default=None)
    args = ap.parse_args()

    import chainladder as cl

    coverage = args.coverage.resolve()
    rows = [json.loads(line) for line in coverage.read_text().splitlines() if line.strip()]
    sample = cl.load_sample("clrd")
    lines: list[str] = []

    def say(text: str = "") -> None:
        print(text, flush=True)
        lines.append(text)

    per_unit = []
    fail = []
    t0 = time.time()
    for row in rows:
        label = str(row["triangle"])
        idx = int(label.rsplit("#", 1)[1])
        try:
            _, size, paid = block_of(sample, idx)
            if size != int(row["n"]):
                raise ValueError(f"IncurLoss size {size} != frozen n {row['n']}")
        except Exception as exc:  # noqa: BLE001
            fail.append({"unit": row["unit"], "error": f"{type(exc).__name__}: {exc}"})
            continue
        k = int(row["anchor"])
        n = int(row["n"])
        n_origins = k + 1

        cell_known, cell_known_missing = [], 0
        cell_future, cell_future_missing = [], 0
        for a in range(k + 1):
            for d in range(1, k - a + 1):
                if np.isfinite(paid[a, d]) and np.isfinite(paid[a, d - 1]):
                    cell_known.append(paid[a, d] - paid[a, d - 1])
                else:
                    cell_known_missing += 1
            for d in range(k - a + 1, n - a):
                if np.isfinite(paid[a, d]) and np.isfinite(paid[a, d - 1]):
                    cell_future.append(paid[a, d] - paid[a, d - 1])
                else:
                    cell_future_missing += 1

        origin_future, origin_future_missing = [], 0
        for a in range(k + 1):
            base_age, end_age = k - a, n - 1 - a
            if np.isfinite(paid[a, base_age]) and np.isfinite(paid[a, end_age]):
                origin_future.append(paid[a, end_age] - paid[a, base_age])
            else:
                origin_future_missing += 1

        origin_train, origin_train_missing, origin_train_cells = [], 0, 0
        for kp in range(2, max(3, k)):
            for a in range(kp + 1):
                origin_train_cells += 1
                age, top = kp - a, k - a
                if top <= age:
                    origin_train_missing += 1
                    continue
                base, end = paid[a, age], paid[a, top]
                # direct_training_rows skips rows whose base cell is non-positive or non-finite;
                # for the amount target the same eligibility is kept so the count matches the
                # rows a direct-arm hurdle would actually see.
                if not (np.isfinite(base) and base > 0 and np.isfinite(end)):
                    origin_train_missing += 1
                    continue
                origin_train.append(end - base)

        per_unit.append({
            "unit": row["unit"], "triangle": label, "n": n, "anchor": k,
            "cell_known": stats(cell_known), "cell_known_cells": int(k * (k + 1) / 2),
            "cell_known_missing": cell_known_missing,
            "cell_future": stats(cell_future), "cell_future_cells": int((k + 1) * (n - 1 - k)),
            "cell_future_missing": cell_future_missing,
            "origin_future": stats(origin_future), "origin_future_cells": n_origins,
            "origin_future_missing": origin_future_missing,
            "origin_train": stats(origin_train), "origin_train_cells": origin_train_cells,
            "origin_train_missing": origin_train_missing,
            "_positive_values": {
                "cell_known": [float(x) for x in cell_known if x > 0],
                "cell_future": [float(x) for x in cell_future if x > 0],
                "origin_future": [float(x) for x in origin_future if x > 0],
                "origin_train": [float(x) for x in origin_train if x > 0],
            },
        })

    say(f"P2a (#43) paid-development target count — {len(per_unit)}/{len(rows)} units, failures {len(fail)}")
    if fail:
        for f in fail:
            say(f"  FAIL {f['unit']}: {f['error']}")
    say(f"read-only: no model fitted, no API calls, no GPU; elapsed {time.time() - t0:.1f}s")
    say("")

    scopes = ("cell_known", "cell_future", "origin_future", "origin_train")
    pooled = {}
    for scope in scopes:
        total = collections.Counter()
        cells = 0
        missing = 0
        pos_values = []
        for d in per_unit:
            s = d[scope]
            for field in ("n", "pos", "zero", "neg", "nonpos"):
                total[field] += s[field]
            cells += d[scope + "_cells"]
            missing += d[scope + "_missing"]
            pos_values.extend(d["_positive_values"][scope])
        n = total["n"]
        slim = {
            "units": len(per_unit), "cells": cells, "finite": n, "missing": missing,
            "pos": total["pos"], "zero": total["zero"], "neg": total["neg"], "nonpos": total["nonpos"],
            "pos_rate": total["pos"] / n if n else None,
            "zero_rate": total["zero"] / n if n else None,
            "neg_rate": total["neg"] / n if n else None,
            "nonpos_rate": total["nonpos"] / n if n else None,
            "positive_severity": positive_quantiles(pos_values),
        }
        pooled[scope] = slim
        q = slim["positive_severity"]
        say(f"POOLED {scope}: cells={cells} finite={n} missing={missing} "
            f"pos={total['pos']} ({slim['pos_rate']:.3f}) zero={total['zero']} ({slim['zero_rate']:.3f}) "
            f"nonpos={total['nonpos']} ({slim['nonpos_rate']:.3f}) neg={total['neg']} ({slim['neg_rate']:.3f})")
        if q:
            say(f"  positive severity n={q['n']} mean={q['mean']:.1f} " +
                " ".join(f"{k}={v:.0f}" for k, v in q["quantiles"].items()))
        say("")

    say("PER-UNIT USABILITY")
    for scope in scopes:
        pos = [d[scope]["pos"] for d in per_unit]
        zero = [d[scope]["zero"] for d in per_unit]
        nonpos = [d[scope]["nonpos"] for d in per_unit]
        finite = [d[scope]["n"] for d in per_unit]
        both_zero = sum(d[scope]["pos"] > 0 and d[scope]["zero"] > 0 for d in per_unit)
        both_nonpos = sum(d[scope]["pos"] > 0 and d[scope]["nonpos"] > 0 for d in per_unit)
        all_nonpos = sum(d[scope]["n"] > 0 and d[scope]["pos"] == 0 for d in per_unit)
        all_zero_finite = sum(d[scope]["n"] == 0 for d in per_unit)
        fully = sum(d[scope]["n"] == d[scope + "_cells"] for d in per_unit)
        say(f"{scope}: finite min/median/max={min(finite)}/{np.median(finite):.0f}/{max(finite)}; "
            f"pos min/median/max={min(pos)}/{np.median(pos):.0f}/{max(pos)}; "
            f"units pos>=1/{sum(x >= 1 for x in pos)} pos>=3/{sum(x >= 3 for x in pos)} "
            f"pos>=5/{sum(x >= 5 for x in pos)} pos>=10/{sum(x >= 10 for x in pos)}; "
            f"both pos&zero={both_zero} both pos&nonpos={both_nonpos} all-nonpos={all_nonpos} "
            f"no-finite={all_zero_finite} fully-observed={fully}/{len(per_unit)}")
    say("")

    say("BY ANCHOR")
    by_anchor = collections.defaultdict(list)
    for d in per_unit:
        by_anchor[d["anchor"]].append(d)
    anchor_summary = {}
    for k in sorted(by_anchor):
        ds = by_anchor[k]
        row = {"units": len(ds)}
        parts = []
        for scope in scopes:
            total = collections.Counter()
            cells = sum(d[scope + "_cells"] for d in ds)
            missing = sum(d[scope + "_missing"] for d in ds)
            for d in ds:
                for field in ("n", "pos", "zero", "neg", "nonpos"):
                    total[field] += d[scope][field]
            u_pos = sum(d[scope]["pos"] >= 1 for d in ds)
            u_pos5 = sum(d[scope]["pos"] >= 5 for d in ds)
            u_both_zero = sum(d[scope]["pos"] > 0 and d[scope]["zero"] > 0 for d in ds)
            u_both_nonpos = sum(d[scope]["pos"] > 0 and d[scope]["nonpos"] > 0 for d in ds)
            row[scope] = {"cells": cells, "missing": missing, "finite": total["n"],
                          "pos": total["pos"], "zero": total["zero"], "neg": total["neg"],
                          "nonpos": total["nonpos"], "units_pos_ge1": u_pos, "units_pos_ge5": u_pos5,
                          "units_both_zero": u_both_zero, "units_both_nonpos": u_both_nonpos}
            parts.append(f"{scope}: finite={total['n']}/{cells} missing={missing} "
                         f"zero={total['zero']} neg={total['neg']} nonpos={total['nonpos']} pos={total['pos']} "
                         f"u(pos>=1)={u_pos} u(pos>=5)={u_pos5} u(both0)={u_both_zero} u(bothNP)={u_both_nonpos}")
        anchor_summary[str(k)] = row
        say(f"anchor {k}: units={len(ds)} | " + " | ".join(parts))
    say("")

    # strip bulky positive values from JSON
    slim_units = []
    for d in per_unit:
        slim_units.append({k: v for k, v in d.items() if k != "_positive_values"})
    result = {
        "issue": 43,
        "cohort": {"units": len(per_unit), "rows": len(rows),
                   "coverage": str(coverage), "failures": fail},
        "pooled": pooled,
        "units": slim_units,
        "by_anchor": anchor_summary,
        "elapsed_seconds": round(time.time() - t0, 2),
    }

    out_dir = args.out_dir
    if out_dir is None:
        out_dir = _ROOT / "results" / "runs" / (time.strftime("%Y%m%d-%H%M%S") + "_paid-hurdle-target-count")
    elif not out_dir.is_absolute():
        out_dir = _ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "count.json").write_text(json.dumps(result, indent=2) + "\n")
    (out_dir / "run.log").write_text("\n".join(lines) + "\n")
    manifest = {
        "run_id": out_dir.name,
        "issue": 43,
        "command": "scripts/paid_hurdle_target_count.py --out-dir " + str(out_dir.relative_to(_ROOT) if out_dir.is_relative_to(_ROOT) else out_dir),
        "revision": git_revision(),
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
                        "packages": package_versions()},
        "cohort": {"coverage": str(coverage.relative_to(_ROOT) if coverage.is_relative_to(_ROOT) else coverage),
                   "units": len(per_unit), "rows": len(rows), "failures": len(fail)},
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    say(f"wrote {out_dir / 'count.json'}, run.log, manifest.json")
    (out_dir / "run.log").write_text("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
