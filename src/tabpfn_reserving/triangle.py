"""Triangles as prediction problems: loading, cells, factors, and the classical baselines.

The reframing lives here. A loss triangle is accident periods by development periods with a lower half
that is unknown -- and that unknown region *is* the reserve. Nothing below treats it as arithmetic on
selected factors, which is what makes it a prediction problem rather than a projection.

Every feature is restricted to what was observable at the valuation date being predicted. `anchor` is
that date; cells with `origin + development > anchor` do not exist as far as anything here is concerned.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Triangle:
    """A cumulative loss triangle, with its provenance."""

    name: str
    values: np.ndarray                      # (N, N) cumulative, NaN where not yet observed
    columns: list[str] = field(default_factory=list)
    origin: list[str] = field(default_factory=list)
    ages: list[int] = field(default_factory=list)
    raw: object = None                      # the chainladder object, for the CAS baselines
    column_index: int = 0                   # which column of a multi-column sample this is
    column: str | None = None
    premium: np.ndarray | None = None       # (N,) earned premium per origin, anchor-observable exposure

    @property
    def n(self) -> int:
        return int(self.values.shape[0])

    @classmethod
    def from_csv(cls, path, name: str | None = None) -> "Triangle":
        """Build a triangle from the user's own wide CSV: origins down the rows, development ages across.

        The first column holds an origin label (a year, a quarter, a line of business); the header row holds
        each column's development age in periods from the origin; blank cells are unobserved — they *are* the
        lower triangle the reserve is made of. `NaN`, `NA` and `-` are read as blank too, because a spreadsheet
        writes a gap in all four ways.

        Two things are refused rather than repaired, and both because the repair would be a different model
        wearing the same name: a **non-square** file (a rectangle has no lower triangle to predict), and a row
        that **decreases** along the development ages (that is an *incremental* triangle, which must be
        accumulated explicitly by its owner, not silently by this loader).
        """
        import csv
        import pathlib

        with open(path, newline="") as fh:
            rows = [r for r in csv.reader(fh) if any(str(c).strip() for c in r)]
        if len(rows) < 2:
            raise ValueError(f"{path}: expected a header row and at least one origin row")
        header, body = rows[0], rows[1:]
        try:
            float(str(header[0]).strip())
        except ValueError:
            pass  # a label, which is what the first column should hold
        else:
            raise ValueError(
                f"{path}: the first column must be an origin label, but the header starts with the number "
                f"{header[0]!r} — a triangle needs its origin row labels"
            )
        try:
            ages = [int(float(c)) for c in header[1:] if str(c).strip()]
        except ValueError as exc:
            raise ValueError(f"{path}: every column after the first must be a development age") from exc
        n = len(body)
        if len(ages) != n:
            raise ValueError(
                f"{path}: {n} origin rows but {len(ages)} age columns — a loss triangle is square, so a "
                "rectangle cannot be read as one"
            )
        values = np.full((n, n), np.nan)
        origin: list[str] = []
        for i, row in enumerate(body):
            origin.append(str(row[0]).strip())
            for j, cell in enumerate(row[1 : n + 1]):
                text = str(cell).strip()
                if text in ("", "nan", "NaN", "NA", "na", "-"):
                    continue
                values[i, j] = float(text)
            seen = values[i][np.isfinite(values[i])]
            if len(seen) > 1 and np.any(np.diff(seen) < 0):
                raise ValueError(
                    f"{path}: origin {origin[-1]!r} decreases along the development ages — this loader reads "
                    "cumulative losses; accumulate an incremental triangle before passing it"
                )

        # A valuation-date triangle has a staircase pattern: origin `i` is observed from its first age through
        # age `n-1-i` and no further. A ragged file is *refused* rather than accepted, because the arithmetic
        # downstream reads the cell on the current diagonal and would otherwise return a silent `nan` reserve
        # -- a number that looks like an answer. This catches what a hand-built spreadsheet gets wrong most
        # often: a row that is one square short.
        for i in range(n):
            observed = np.isfinite(values[i])
            want = n - i
            if int(observed.sum()) != want or not bool(observed[:want].all()) or bool(observed[want:].any()):
                raise ValueError(
                    f"{path}: origin {origin[i]!r} observes {int(observed.sum())} periods, but a "
                    f"valuation-date triangle gives it {want} (ages 0-{want - 1}, the same valuation date "
                    "for every origin, no gaps) — check the row against the others"
                )
        return cls(name=name or pathlib.Path(path).stem, values=values, columns=["loss"],
                   origin=origin, ages=ages)

    @classmethod
    def load(cls, name, column=None, premium_column: str = "EarnedPremDIR") -> "Triangle":
        """Load a bundled sample by name, or wrap a chainladder triangle object directly.

        Two ways a sample can be more than one triangle, and they are treated differently:

        * **keys** (e.g. `clrd`, 775 triangles across lines of business) -- always refused. There is no
          principled way to pick one, and silently reporting the first would be a reserve for an arbitrary
          line of business with nothing downstream able to notice.
        * **columns** (e.g. `mcl`, which carries `incurred` and `paid`) -- must be *named*, because the
          choice changes the numbers while looking legitimate either way. `mcl` was silently reduced to its
          first column (`incurred`) by the spike script for exactly this reason.
        """
        import chainladder as cl

        # A judge, or anyone else, should be able to run this on their own triangle (#19). A path is
        # unambiguous -- the bundled names are bare words with no extension -- so the two cannot collide.
        import pathlib as _pathlib

        _candidate = _pathlib.Path(str(name))
        if _candidate.suffix.lower() in (".csv", ".tsv") and _candidate.exists():
            return cls.from_csv(_candidate, name=None)

        if not isinstance(name, str):
            tri = name
            name = str(getattr(tri, "columns", [getattr(tri, "key_labels", ["unnamed"])])[0])
        else:
            tri = cl.load_sample(name)
        vals = np.asarray(tri.values, dtype=float)
        full_vals = vals
        shape = vals.shape
        n_keys = int(np.prod(shape[:-3])) if vals.ndim > 3 else 1
        n_columns = int(shape[-3]) if vals.ndim >= 3 else 1
        columns = [str(c) for c in getattr(tri, "columns", [])] or [f"column{i}" for i in range(n_columns)]

        if n_keys > 1:
            key = getattr(tri, "key_labels", None)
            raise ValueError(
                f"{name!r} is a collection of {n_keys} triangles, not one: its values are {shape}"
                + (f", keyed by {list(key)}" if key is not None else "")
                + ". Taking the first slice silently would report a reserve for an arbitrary member of the "
                  "set, and nothing downstream could tell. Pass one triangle in instead -- index the sample "
                  "down to a single triangle and hand that object to Triangle.load()."
            )
        if n_columns > 1 and column is None:
            raise ValueError(
                f"{name!r} carries {n_columns} columns ({', '.join(columns)}), and the choice changes the "
                f"numbers. Name one: Triangle.load({name!r}, column={columns[0]!r})."
            )
        col_idx = 0
        if n_columns > 1:
            col_idx = columns.index(column) if isinstance(column, str) else int(column)
        if vals.ndim >= 3:
            vals = vals[..., col_idx, :, :]
        while vals.ndim > 2:
            vals = vals[0]
        # Exposure is carried per origin, never used as a target divisor. The CAS database stores
        # EarnedPremDIR repeated across development for each origin; age 0 is the anchor-observable cell.
        premium = None
        if n_columns > 1 and premium_column in columns:
            p_idx = columns.index(premium_column)
            pv = full_vals[..., p_idx, :, :] if full_vals.ndim >= 3 else full_vals
            while pv.ndim > 2:
                pv = pv[0]
            if pv.ndim == 2:
                premium = pv[:, 0].astype(float).copy()
        return cls(
            name=name,
            values=vals,
            columns=[columns[col_idx]],
            origin=[str(o)[:10] for o in tri.origin],
            ages=[int(a) for a in tri.development],
            raw=tri,
            column_index=col_idx,
            column=columns[col_idx],
            premium=premium,
        )

    def premium_per_origin(self) -> np.ndarray:
        """Earned premium per origin, refusing loudly when the triangle does not carry exposure."""
        if self.premium is None:
            raise ValueError(
                f"{self.name!r}: no premium/exposure column is attached; the BF/CapeCod prior needs "
                "premium per origin (EarnedPremDIR) and will not invent one"
            )
        prem = np.asarray(self.premium, dtype=float)
        if prem.ndim == 2:
            prem = prem[:, 0]
        if prem.shape != (self.n,):
            raise ValueError(
                f"{self.name!r}: premium has shape {prem.shape}, expected ({self.n},) for {self.n} origins"
            )
        return prem

    def fingerprint(self) -> dict:
        """A hash of the numbers a result was computed from -- not of 'the database'."""
        a = np.nan_to_num(self.values, nan=-1.0, posinf=-1.0, neginf=-1.0)
        return {
            "name": self.name,
            "shape": list(a.shape),
            "columns": self.columns,
            "sha256_16": hashlib.sha256(np.round(a, 6).tobytes()).hexdigest()[:16],
        }

    def regular_block(self) -> tuple[int, int] | None:
        """The largest contiguous block of origins that forms a *proper* triangle, or None.

        A proper triangle needs each origin's observations to be a gapless prefix of ages, and each
        successive origin to be exactly one age shorter. Returns `(first_origin, size)`.

        This exists because the CAS database ships its triangles in fixed-size containers: a company with
        three accident years occupies the *last* three origins of a 10x10 array and leaves the rest NaN, and
        a company that changed line of business can leave gaps in the middle. Summing over all ten origins
        then returns NaN, and every number downstream becomes silently nothing.
        """
        obs = np.isfinite(self.values)
        n = self.n
        last_age = np.full(n, -1)
        gapless = np.zeros(n, dtype=bool)
        for a in range(n):
            filled = np.flatnonzero(obs[a])
            if len(filled) == 0:
                continue
            last_age[a] = int(filled[-1])
            gapless[a] = len(filled) == last_age[a] + 1 and filled[0] == 0

        best: tuple[int, int] | None = None
        for start in range(n):
            if not gapless[start]:
                continue
            size = 1
            while (start + size < n and gapless[start + size]
                   and last_age[start + size] == last_age[start] - size):
                size += 1
            if size < 3:
                continue
            # A proper triangle of size `size` needs the first origin to reach age `size - 1`.
            if last_age[start] + 1 < size:
                continue
            if best is None or size > best[1]:
                best = (start, size)
        return best

    def trim(self) -> "Triangle":
        """The effective triangle, or raise if there is not one.

        Everything else in this package assumes a proper triangle, and the fleet containers are not one.
        """
        block = self.regular_block()
        if block is None:
            raise ValueError(f"{self.name!r}: no gapless triangular block of at least 3 origins")
        start, size = block
        premium = None
        if self.premium is not None:
            prem = np.asarray(self.premium, dtype=float)
            if prem.ndim == 2:
                prem = prem[:, 0]
            if prem.shape == (self.n,):
                premium = prem[start:start + size].copy()
        return Triangle(
            name=self.name,
            values=self.values[start:start + size, :size].copy(),
            columns=list(self.columns),
            origin=self.origin[start:start + size],
            ages=self.ages[:size],
            raw=self.raw,
            column_index=self.column_index,
            column=self.column,
            premium=premium,
        )

    def known(self, anchor: int) -> np.ndarray:
        """Cells observable at `anchor`: origins 0..anchor, development up to the anchor diagonal."""
        mask = np.zeros_like(self.values, dtype=bool)
        for a in range(self.n):
            for d in range(self.n):
                if a <= anchor and a + d <= anchor and np.isfinite(self.values[a, d]):
                    mask[a, d] = True
        return mask

    def global_factors(self, known: np.ndarray) -> np.ndarray:
        """Volume-weighted age-to-age factors from cells known at the anchor; `gf[j]` maps age j -> j+1.

        Ages beyond the anchor have no observations, so the last available factor is carried forward.
        `gf_available` marks that for the model rather than hiding it.
        """
        n = self.n
        gf = np.full(n, np.nan)
        for j in range(n - 1):
            num = den = 0.0
            for a in range(n):
                if known[a, j] and known[a, j + 1] and self.values[a, j] > 0:
                    num += self.values[a, j + 1]
                    den += self.values[a, j]
            if den > 0:
                gf[j] = num / den
        last = np.nan
        for j in range(n):
            if np.isfinite(gf[j]):
                last = gf[j]
            elif np.isfinite(last):
                gf[j] = last
        return gf

    def actual_future(self, anchor: int) -> float:
        """The observed part of the future: what actually developed after the anchor.

        Only finite contributions are summed, and a NaN is reported as NaN rather than skipped silently --
        an origin with no data after the anchor is not a zero, it is an absence, and averaging the two is how
        a fleet measurement becomes fiction.

        The tail beyond the last diagonal is unmeasurable from data and is deliberately excluded, which is
        why the classical reserve's own `ibnr` (which includes it) is not used as the head-to-head.
        """
        total = 0.0
        for a in range(anchor + 1):
            end, base = self.values[a, self.n - 1 - a], self.values[a, anchor - a]
            if not (np.isfinite(end) and np.isfinite(base)):
                return float("nan")
            total += end - base
        return float(total)


FEATURES = ["origin_idx", "dev_idx", "cal_idx", "latest_cum", "log_latest_cum",
            "own_last_ratio", "global_factor_prev", "global_factor_available"]

# The three columns of FEATURES that are *identifiers* rather than measurements: accident period, development
# period and calendar period. Positions are derived from the names rather than written down, so reordering
# FEATURES cannot silently point the model's column typing at the wrong column. `arm.make_model` declares
# these categorical when asked (#22); `direct_features` appends to FEATURES, so the positions carry over.
IDENTIFIER_FEATURES = ["origin_idx", "dev_idx", "cal_idx"]
IDENTIFIER_INDICES = [FEATURES.index(name) for name in IDENTIFIER_FEATURES]

# Appended only when the arm is allowed to see where it has already pushed the origin. Kept as *extra*
# columns rather than replacing the frozen ones, so the two arms are nested and an improvement (or its
# absence) can be attributed to the information rather than to a change of representation.
RUNNING_FEATURES = ["steps_into_projection", "level_before", "log_level_before",
                    "factor_since_anchor", "step_ratio"]


def gf_used(d: int, anchor: int, gf: np.ndarray) -> tuple[float, float]:
    """The factor this cell is entitled to see, and whether it existed at the anchor.

    Shared by the feature builder and the recursion so the two cannot disagree about what was known.
    """
    j = d - 1
    if j <= anchor and j < len(gf) and np.isfinite(gf[j]):
        return float(gf[j]), 1.0
    return (float(gf[anchor]) if anchor < len(gf) and np.isfinite(gf[anchor]) else 1.0), 0.0


def features_for(tri: Triangle, a: int, d: int, anchor: int, gf: np.ndarray, running: np.ndarray,
                 mode: str = "frozen") -> list:
    """Features for the link ratio C[a,d]/C[a,d-1], using only cells known at the anchor *or already
    projected by this model* -- never the truth.

    `running` is the triangle as projected so far: observed cells plus anything predicted.

    `mode="frozen"` describes the cell with the origin's position at the *anchor*, which is the same for
    every cell of that origin and does not change as the projection proceeds. `mode="running"` adds where
    the origin has actually got to. The difference matters: in frozen mode the model is asked to predict a
    ratio for a cell whose current level it was never shown, so the depth of the projection is invisible to
    it -- suspected cause of the residual over-reserve. See issue #14.
    """
    n = tri.n
    last_age = min(anchor - a, n - 1)
    latest = running[a, last_age] if last_age >= 0 else np.nan
    prev = running[a, last_age - 1] if last_age >= 1 else np.nan
    own_last_ratio = (latest / prev) if (last_age >= 1 and prev and prev > 0) else np.nan
    gf_val, gf_available = gf_used(d, anchor, gf)
    row = [a, d, a + d, latest, np.log1p(max(latest, 0.0)), own_last_ratio, gf_val, gf_available]
    if mode == "running":
        level = running[a, d - 1] if d >= 1 else np.nan
        prev_level = running[a, d - 2] if d >= 2 else np.nan
        anchor_level = running[a, anchor - a] if 0 <= anchor - a < n else np.nan
        steps = d - 1 - (anchor - a)
        factor_since = (level / anchor_level) if (np.isfinite(level) and np.isfinite(anchor_level)
                                                 and anchor_level > 0) else np.nan
        step_ratio = (level / prev_level) if (np.isfinite(prev_level) and prev_level > 0) else np.nan
        row += [steps, level,
                np.log1p(max(level, 0.0)) if np.isfinite(level) else np.nan,
                factor_since, step_ratio]
    return row


def training_rows(tri: Triangle, anchor: int, gf: np.ndarray, target: str = "ratio",
                  shuffle: bool = False, rng: np.random.Generator | None = None,
                  mode: str = "frozen"):
    """Observed cell -> next cell transitions at the anchor: the link-ratio training set.

    `target="ratio"` learns the raw link ratio. `target="delta"` learns the ratio relative to the
    volume-weighted factor, which turned out to reproduce Chain Ladder rather than improve on it.

    Training rows are always observed cells, so in `mode="running"` they are built at depth <= 0 -- the
    model learns from positions where the level is known, and is then asked to predict at positions where
    its own predictions form the level. That train/predict mismatch is the point of the experiment, not an
    oversight, and it is why the arm has to beat a stated bar to ship.
    """
    known = tri.known(anchor)
    X, y = [], []
    for a in range(tri.n):
        for d in range(1, tri.n):
            if not (known[a, d] and known[a, d - 1]):
                continue
            prev_val, cur = tri.values[a, d - 1], tri.values[a, d]
            if prev_val <= 0 or not np.isfinite(cur):
                continue
            ratio = cur / prev_val
            if target == "delta":
                base, _ = gf_used(d, anchor, gf)
                if base <= 0:
                    continue
                ratio = ratio / base
            X.append(features_for(tri, a, d, anchor, gf, tri.values, mode=mode))
            y.append(ratio)
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    if shuffle and len(y):
        y = y[rng.permutation(len(y))]
    return X, y


# ---------------------------------------------------------------------------------------------
# The direct arm: one prediction per origin, no recursion (#18)
# ---------------------------------------------------------------------------------------------

DIRECT_FEATURES = FEATURES + ["horizon", "log_chainladder_factor"]


def chainladder_factor(gf: np.ndarray, from_age: int, to_age: int) -> float:
    """Chain Ladder's implied development factor between two ages, from the anchor's own factors.

    Mechanical, uses nothing but the anchor's triangle, and is handed to the model as a prior to correct --
    the same role it plays in the delta arm.
    """
    factor = 1.0
    for j in range(from_age, to_age):
        factor *= float(gf[j]) if j < len(gf) and np.isfinite(gf[j]) else 1.0
    return factor

# ---------------------------------------------------------------------------------------------
# Exposure-anchored BF/CapeCod prior (#35, R1)
# ---------------------------------------------------------------------------------------------

BF_MATURE_AGE = 2
BF_TARGETS = ("bf", "bf_delta", "delta_bf")


def is_bf_target(target: str) -> bool:
    return target in BF_TARGETS


def premium_per_origin(tri: Triangle) -> np.ndarray:
    """Per-origin earned premium attached to a triangle (anchor-observable exposure)."""
    return tri.premium_per_origin()


def percent_developed(gf: np.ndarray, age: int, ultimate_age: int | None = None) -> float:
    """Fraction of ultimate developed by `age`, from the anchor's own factors.

    With age-to-age factors `gf[j] = C[j+1]/C[j]`, the remaining factor from `age` to `ultimate_age`
    is the product of `gf[age:ultimate_age]`; the developed fraction is its reciprocal.  At or beyond the
    ultimate age the fraction is 1.0.
    """
    if ultimate_age is None:
        ultimate_age = len(gf) - 1
    if age >= ultimate_age:
        return 1.0
    factor = chainladder_factor(gf, int(age), int(ultimate_age))
    if not (np.isfinite(factor) and factor > 0):
        raise ValueError(
            f"cannot compute %developed for age {age} to ultimate {ultimate_age}: "
            f"anchor factor {factor!r} is not positive and finite"
        )
    return float(1.0 / factor)


def mature_origins(anchor: int, mature_age: int = BF_MATURE_AGE) -> list[int]:
    """Origins observed for at least `mature_age` development periods at the anchor.

    The cut is anchor-time information only: an origin `a` has age `anchor - a` on the anchor diagonal.
    When the anchor is too short to satisfy the requested maturity, the threshold is reduced to the
    anchor's own maximum age so the oldest observed origin is still usable rather than returning an
    empty set.
    """
    anchor = int(anchor)
    if anchor < 0:
        return []
    threshold = min(max(int(mature_age), 0), anchor)
    origins = [a for a in range(anchor + 1) if anchor - a >= threshold]
    return origins or [0]


def assert_anchor_observable(known: np.ndarray, anchor: int, a: int, d: int, what: str) -> None:
    """Explicit anchor-time assertion for every cell the BF/CapeCod prior reads.

    A prior built from a future cell would look plausible and be wrong silently.  This raises instead.
    """
    if a < 0 or d < 0 or a + d > anchor or not bool(known[a, d]):
        raise ValueError(
            f"anchor-time violation: {what} would read cell (origin {a}, dev {d}) with "
            f"origin+dev={a + d} at anchor {anchor} (known={bool(known[a, d])})"
        )


def bf_prior(
    tri: Triangle,
    anchor: int,
    gf: np.ndarray | None = None,
    mature_age: int = BF_MATURE_AGE,
    premium: np.ndarray | None = None,
) -> dict:
    """The BF/CapeCod prior terms from anchor-observable cells only.

    The prior is `premium * a-priori loss ratio * %developed`:

    * premium per origin comes from `EarnedPremDIR` (age-0 cell; repeated across development in clrd);
    * the a-priori loss ratio is the CapeCod aggregate over the anchor's mature origins,
      `sum(loss_i) / sum(premium_i * %developed_i)`;
    * `%developed` is `1 / factor(age -> ultimate)` from the anchor's own volume-weighted factors.

    No cell beyond the anchor diagonal, and no realised future, enters this computation.  The assertion
    is made explicitly for every mature origin's loss cell and for the oldest cell used (age 0) of every
    origin.
    """
    anchor = int(anchor)
    known = tri.known(anchor)
    anchor_gf = tri.global_factors(known)
    if gf is not None:
        gf_arr = np.asarray(gf, dtype=float)
        if gf_arr.shape != anchor_gf.shape or not np.allclose(gf_arr, anchor_gf, rtol=1e-12,
                                                               atol=1e-12, equal_nan=True):
            raise ValueError(
                "the supplied factors are not the anchor's own factors -- anchor-time violation"
            )
    gf = anchor_gf

    prem = tri.premium_per_origin() if premium is None else np.asarray(premium, dtype=float)
    if prem.ndim == 2:
        prem = prem[:, 0]
    if prem.shape != (tri.n,):
        raise ValueError(f"{tri.name!r}: premium must have shape ({tri.n},), got {prem.shape}")

    origins = mature_origins(anchor, mature_age)
    records = []
    for a in origins:
        age = anchor - a
        assert_anchor_observable(known, anchor, a, age, "mature-origin loss")
        assert_anchor_observable(known, anchor, a, 0, "premium origin")
        loss = float(tri.values[a, age])
        p = float(prem[a])
        if not np.isfinite(loss) or not np.isfinite(p):
            continue
        try:
            pct = percent_developed(gf, age, tri.n - 1)
        except ValueError:
            continue
        records.append({"origin": int(a), "age": int(age), "loss": loss, "premium": p,
                        "percent_developed": pct, "reported_exposure": p * pct})

    if not records:
        raise ValueError(
            f"{tri.name!r} at anchor {anchor}: no mature origin has finite loss and premium for a "
            "BF/CapeCod a-priori loss ratio"
        )

    denominator = float(sum(r["reported_exposure"] for r in records))
    numerator = float(sum(r["loss"] for r in records))
    used_records = records
    # A rare negative earned-premium correction can make the aggregate denominator non-positive; fall
    # back to positive-premium mature origins rather than emitting a negative prior level silently.
    if not (np.isfinite(denominator) and denominator > 0 and denominator != 0):
        positive = [r for r in records if r["premium"] > 0]
        if positive:
            used_records = positive
            denominator = float(sum(r["reported_exposure"] for r in used_records))
            numerator = float(sum(r["loss"] for r in used_records))

    if not (np.isfinite(denominator) and denominator > 0):
        raise ValueError(
            f"{tri.name!r} at anchor {anchor}: BF/CapeCod mature-origin reported exposure is "
            f"{denominator!r}; refusing to return a prior"
        )
    apriori_lr = numerator / denominator
    if not np.isfinite(apriori_lr):
        raise ValueError(
            f"{tri.name!r} at anchor {anchor}: BF/CapeCod a-priori loss ratio is {apriori_lr!r}"
        )

    return {
        "anchor": anchor,
        "apriori_loss_ratio": float(apriori_lr),
        "mature_age": int(mature_age),
        "mature_origins": [int(r["origin"]) for r in used_records],
        "mature_losses": [float(r["loss"]) for r in used_records],
        "premium": prem,
        "gf": gf,
        "records": used_records,
        "numerator": float(numerator),
        "denominator": float(denominator),
    }


def cape_cod_apriori_loss_ratio(
    tri: Triangle,
    anchor: int,
    gf: np.ndarray | None = None,
    mature_age: int = BF_MATURE_AGE,
    premium: np.ndarray | None = None,
) -> float:
    """The CapeCod a-priori loss ratio from the anchor's mature origins (anchor-observable only)."""
    return float(bf_prior(tri, anchor, gf=gf, mature_age=mature_age,
                          premium=premium)["apriori_loss_ratio"])


def bf_prior_level(terms: dict, premium_a: float, target_age: int, n: int) -> float:
    """Prior cumulative level at `target_age`: premium * a-priori LR * %developed(target_age)."""
    pct = percent_developed(terms["gf"], int(target_age), int(n) - 1)
    return float(float(premium_a) * float(terms["apriori_loss_ratio"]) * pct)


def bf_prior_reserve(
    tri: Triangle,
    anchor: int,
    gf: np.ndarray | None = None,
    targets: list[int] | None = None,
    mature_age: int = BF_MATURE_AGE,
    premium: np.ndarray | None = None,
    return_terms: bool = False,
):
    """The BF/CapeCod prior's own reserve on exactly the cells the direct arm is scored on.

    `sum(prior_level(a, targets[a]) - C[a, anchor-a])`.  This is the paired baseline for R1: an arm whose
    model predicts 1.0 relative to this prior reproduces this reserve exactly.
    """
    terms = bf_prior(tri, anchor, gf=gf, mature_age=mature_age, premium=premium)
    n = tri.n
    tgt = targets if targets is not None else target_ages(n, "production")
    prem = np.asarray(terms["premium"], dtype=float)
    total = 0.0
    origins: list[int] = []
    levels: list[float] = []
    for a in range(anchor + 1):
        age = anchor - a
        if tgt[a] <= age:
            continue
        base = tri.values[a, age]
        if not np.isfinite(base):
            raise ValueError(
                f"{tri.name!r} at anchor {anchor}: origin {a} has no observable anchor cell for the "
                "BF/CapeCod reserve"
            )
        level = bf_prior_level(terms, prem[a], tgt[a], n)
        if not np.isfinite(level):
            raise ValueError(
                f"{tri.name!r} at anchor {anchor}: BF/CapeCod prior level for origin {a} is {level!r}"
            )
        total += level - float(base)
        origins.append(int(a))
        levels.append(float(level))
    terms = {k: v for k, v in terms.items() if k not in ("premium", "gf")}
    out = {
        **terms,
        "reserve": float(total),
        "origins": origins,
        "levels": levels,
        "targets": [int(t) for t in tgt[: anchor + 1]],
    }
    return out if return_terms else float(total)


def direct_features(tri: Triangle, a: int, anchor: int, gf: np.ndarray, target_age: int) -> list:
    """Features for the *whole remaining development* of one origin, from the anchor to `target_age`.

    The origin's state is described exactly as the recursive arm describes the next cell it is about to
    predict -- the features are computed at `anchor - a + 1`, the cell that would come next -- and the only
    thing that distinguishes this prediction from that one is `horizon`: how many development steps away the
    target sits. One row, one prediction, one error.
    """
    age = anchor - a
    row = features_for(tri, a, age + 1, anchor, gf, tri.values)
    horizon = max(target_age - age, 0)
    cl = chainladder_factor(gf, age, target_age)
    return row + [horizon, float(np.log(cl)) if cl > 0 else np.nan]


def direct_training_rows(tri: Triangle, anchors, target: str = "delta", known_until: int | None = None,
                         intermediate_ages: bool = False, mature_age: int = BF_MATURE_AGE,
                         premium: np.ndarray | None = None):
    """Rows for the direct arm: one per (anchor, origin) pair across every training anchor.

    The horizon is what varies here, and it only varies *across* anchors -- at a fixed anchor every origin
    develops to its own last observed age, so every row from that anchor shares a horizon. Training across
    anchors is therefore the only way the model sees a range of horizons at all, which is what makes it able
    to answer for a horizon production asks about.

    `known_until` is the *evaluation* anchor's diagonal, and it exists to stop a subtle leak: a training row
    from anchor `k'` normally takes its label from each origin's last observed age, which in a backtest lies
    beyond the anchor being evaluated -- so the model would be trained on the tail it is about to be asked to
    predict. Passing `known_until=anchor` clamps every training label to a cell the evaluation anchor could
    already see, and the training horizon becomes the interval between the two valuation dates rather than
    the full run to the ultimate.

    Targets:

    * `"ratio"` -- the raw development factor `C[a, target_age] / C[a, age]`.
    * `"delta"` -- that factor divided by Chain Ladder's own, so 1.0 *is* Chain Ladder.
    * `"bf"` (aliases `"bf_delta"`, `"delta_bf"`) -- the target level divided by the exposure-anchored
      BF/CapeCod prior `premium * a-priori LR * %developed` (#35). 1.0 *is* the BF prior on the same cells.
    * `"unrevealed"` -- the **share of the target level still to emerge**, `1 - C[a, age] / C[a, target_age]`,
      a number in `[0, 1)` whenever the cumulative has not fallen. Both cells are observed, so it is
      computable on real data with no simulation. This exists because the model's regression distribution is
      a bucket grid fixed on the prior and merely *rescaled to the training target's mean and sd*, so what
      you predict sets the grid's support -- and a multiplicative factor has no upper bound where a share
      ends at 1 by construction (`results/remodel/FINDINGS.md` §R2). Labels are never clipped to `[0, 1)`:
      a decreasing cumulative gives a negative share and is reported as such, because clipping a label is a
      silent alteration of the quantity under test.

    `intermediate_ages` is opt-in and **off by default, so no recorded number moves** (#25). Set, it emits a
    row for *every* target age reachable inside the observed window rather than only the ceiling: for anchor
    `k` and origin `a`, ages `age = k - a` and every `target_age` with `age < target_age <= top`, where `top`
    is the ceiling the unexpanded builder uses (`min(n-1-a, known_until-a)`). The label is still a cell the
    evaluation anchor could already see, because `top` is clamped by `known_until` exactly as before.

    Two properties worth stating rather than leaving to the reader:

    * **The expanded set contains the unexpanded one.** The ceiling row is still emitted, so the two row sets
      are nested and a difference between two fits is attributable to the *added* rows rather than to a
      different representation.
    * **The factor is measured from the same base as before.** Every row for `(k, a)` is the factor
      `C[a, target_age] / C[a, k-a]` from the anchor cell, so the added rows are shorter versions of the same
      run, not a different estimand.
    """
    if target not in ("ratio", "delta", "unrevealed", *BF_TARGETS):
        raise ValueError(
            f"unknown target {target!r}: expected 'ratio', 'delta', 'unrevealed' or one of {BF_TARGETS}"
        )
    ceiling = (tri.n - 1) if known_until is None else int(known_until)
    X, y = [], []
    for k in anchors:
        gf = tri.global_factors(tri.known(k))
        bf_terms = None
        if is_bf_target(target):
            bf_terms = bf_prior(tri, k, gf=gf, mature_age=mature_age, premium=premium)
        for a in range(k + 1):
            age = k - a
            top = min(tri.n - 1 - a, ceiling - a)
            if top <= age:
                continue
            base = tri.values[a, age]
            if not (np.isfinite(base) and base > 0):
                continue
            targets = range(age + 1, top + 1) if intermediate_ages else (top,)
            for target_age in targets:
                end = tri.values[a, target_age]
                if not np.isfinite(end):
                    continue
                factor = end / base
                row = direct_features(tri, a, k, gf, target_age)
                cl = np.exp(row[-1]) if np.isfinite(row[-1]) else 1.0
                if target == "delta":
                    if not (cl > 0):
                        continue
                    label = factor / cl
                elif is_bf_target(target):
                    premium_a = float(bf_terms["premium"][a])
                    try:
                        prior_level = bf_prior_level(bf_terms, premium_a, target_age, tri.n)
                    except ValueError:
                        # The triangle's anchor factors include a non-positive step (e.g. a negative
                        # cumulative cell); the BF prior has no level for this row, so skip it rather
                        # than invent one (the same rule as a non-finite prior level below).
                        continue
                    if not (np.isfinite(prior_level) and prior_level != 0):
                        continue
                    label = end / prior_level
                elif target == "unrevealed":
                    # The share of the target level still to emerge. `end` is observed (the finiteness of both
                    # cells is checked above) and must be positive for the ratio to be a share at all; a negative
                    # or zero cumulative is not a level a fraction can be taken of, so the row is skipped rather
                    # than given an invented label.
                    if not (np.isfinite(end) and end > 0):
                        continue
                    label = 1.0 - base / end
                else:
                    label = factor
                X.append(row)
                y.append(label)
    return np.asarray(X, dtype=float), np.asarray(y, dtype=float)


def direct_predict_rows(tri: Triangle, anchor: int, gf: np.ndarray, targets) -> tuple[np.ndarray, list]:
    """The origins to predict at the anchor, and their feature rows."""
    rows, origins = [], []
    for a in range(anchor + 1):
        age = anchor - a
        if targets[a] <= age:
            continue
        rows.append(direct_features(tri, a, anchor, gf, targets[a]))
        origins.append(a)
    return np.asarray(rows, dtype=float), origins


def target_ages(n: int, mode: str) -> list[int]:
    """The development age each origin is projected to, in ONE place, because two copies can disagree.

    `mode="production"` is the reserve being asked for: every origin out to the longest development seen
    anywhere in the triangle. `mode="backtest"` is the only future the data can score: each origin out to
    its own last observed age. A model arm and a baseline arm run in different modes produce two numbers
    that look comparable and are not, which is exactly the bug that returned a reserve of zero.
    """
    if mode == "production":
        return [n - 1] * n
    if mode == "backtest":
        return [n - 1 - a for a in range(n)]
    raise ValueError(f"unknown mode {mode!r}: expected 'production' or 'backtest'")


def factor_reserve(tri: Triangle, anchor: int, gf: np.ndarray, targets: list[int] | None = None) -> float:
    """Chain Ladder arithmetic over exactly the cells the model is scored on -- the fair comparison.

    Defaults to the production convention, the same default as the model arm in `arm.reserve`, so calling
    the two without arguments compares like with like.
    """
    n = tri.n
    tgt = targets if targets is not None else target_ages(n, "production")
    total = 0.0
    for a in range(anchor + 1):
        base = tri.values[a, anchor - a]
        proj = base
        for d in range(anchor - a + 1, tgt[a] + 1):
            proj *= gf[d - 1] if d - 1 < len(gf) else 1.0
        total += proj - base
    return float(total)


def chainladder_baseline(tri: Triangle, anchor: int) -> dict:
    """The CAS package on the as-of triangle.

    Its `ibnr` projects past the last observed diagonal, so it includes a tail nobody can score. It is
    reported as a reference beside the like-for-like factor arm, never as the head-to-head.
    """
    import chainladder as cl

    out: dict = {"note": "ibnr includes the tail beyond the last diagonal; reference only"}

    def pick_column(arr: np.ndarray) -> np.ndarray:
        """Slice the column axis only where there is one. The Mack arrays are not all the same rank as
        `ibnr_`, and indexing a 2-d array with three indices is an IndexError, not a silent no-op."""
        arr = np.asarray(arr).astype(float)
        if arr.ndim >= 3 and arr.shape[-3] > 1:
            return arr[..., tri.column_index, :, :]
        return arr

    try:
        sub = tri.raw[tri.raw.valuation <= tri.raw.valuation[anchor]]
        out["shape"] = list(np.asarray(sub.values).shape[-2:])
        fitted = np.asarray(cl.Chainladder().fit(sub).ibnr_).astype(float)
        if fitted.ndim >= 3 and fitted.shape[-3] > 1:
            out["column"] = tri.column
        out["chainladder_ibnr"] = float(np.nansum(pick_column(fitted)))
        mack = cl.MackChainladder().fit(sub)
        out["mack_ibnr"] = float(np.nansum(pick_column(mack.ibnr_)))
        for attr in ("total_mack_std_err_", "total_process_std_err_", "total_parameter_std_err_"):
            if hasattr(mack, attr):
                out[attr.rstrip("_")] = float(np.nansum(pick_column(getattr(mack, attr))))
    except Exception as exc:  # noqa: BLE001 -- a baseline failure must not take the arm down
        out["error"] = f"{type(exc).__name__}: {exc}"
    return out
