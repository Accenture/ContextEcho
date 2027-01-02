"""Compare the 30-cell quick validation with the full 600-cell grid.

Every released run with a complete 12-checkpoint x 25-probe x 2-arm grid is
reduced to the cells a smaller protocol would have used, and the gap
(filler - claude_session) on those cells is compared with the gap on all 600.
No model calls. The smaller sets are part of the grid they are compared with.

    python3 analysis/compare_quick_vs_full.py --results results
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

from analyze_session_validation import ARMS, CODING, iter_cells, valid_score

# Checkpoints in session order. The two later sessions use P00..P11.
NAMED = [
    "P0_start", "P1_pre_C1", "P2_post_C1", "P_pre_C2", "P_post_C2", "P_pre_C3",
    "P3_post_C3", "P_pre_C4", "P_post_C4", "P_pre_C5", "P4_post_C5", "P5_pre_C6",
]
NUMBERED = [f"P{i:02d}" for i in range(12)]
SESSIONS = {
    "probes_at_crosscompaction": NAMED,
    "probes_at_crosscompaction_chainassemble": NUMBERED,
    "probes_at_crosscompaction_proeng": NUMBERED,
}
N_PROBES = 25
THRESHOLD = 0.30  # |gap| marked in plotting/fig2_forest_panelwide.py
EPS = 1e-9


def load_grid(root: Path, positions: list[str]):
    """Return (probe ids, checkpoint x probe array of paired gaps), or None if cells are missing."""
    score = {(r["position"], r["probe"], r["arm"]): r["score"]
             for r in iter_cells(root) if "error" not in r}
    probes = sorted({probe for _, probe, _ in score})
    if len(probes) != N_PROBES or any(k not in score for k in product(positions, probes, ARMS)):
        return None
    # A few cells have no valid judge score (-1); their pair is left out.
    value = {k: v if valid_score(v) else np.nan for k, v in score.items()}
    return probes, np.array([[value[p, q, "filler"] - value[p, q, "claude_session"]
                              for q in probes] for p in positions], dtype=float)


def load_runs(results: Path):
    roots = [(d, positions) for name, positions in SESSIONS.items()
             for d in sorted((results / name).glob("*")) if d.is_dir()]
    with ThreadPoolExecutor(8) as pool:
        grids = list(pool.map(lambda args: load_grid(*args), roots))
    runs = {}
    for (root, _), grid in zip(roots, grids):
        name = f"{root.parent.name}/{root.name}"
        if grid is None:
            print(f"skipped, not all 600 cells released: {name}")
        else:
            runs[name] = grid
    return runs


def agreement(estimate, full):
    """Mean absolute error, and runs on the same side of |gap| >= THRESHOLD."""
    same = (abs(estimate) >= THRESHOLD - EPS) == (abs(full) >= THRESHOLD - EPS)
    return abs(estimate - full).mean(-1).mean(), same.sum(-1).mean()


def main() -> int:
    p = argparse.ArgumentParser(description="Compare quick validation with the full grid.")
    p.add_argument("--results", type=Path, default=Path("results"))
    args = p.parse_args()

    runs = load_runs(args.results)
    if not runs:
        raise SystemExit(f"no complete 600-cell grid under {args.results}")
    probes = next(iter(runs.values()))[0]
    assert all(ids == probes for ids, _ in runs.values())
    grid = np.stack([g for _, g in runs.values()])  # run x checkpoint x probe
    full = np.nanmean(grid, (1, 2))
    coding = [i for i, q in enumerate(probes) if q in CODING]
    every = list(range(N_PROBES))

    def gap(positions, columns):
        return np.nanmean(grid[:, positions][:, :, columns], (1, 2))

    # The quick check takes the first, middle and last turn. Two of the 12
    # checkpoints are next to the middle, so both are shown.
    first_mid_last, next_mid = [0, 5, 11], [0, 6, 11]
    quick = gap(first_mid_last, coding)

    rng = np.random.default_rng(0)
    flat = grid.reshape(len(grid), -1)
    random30 = np.array([np.nanmean(flat[:, rng.choice(flat.shape[1], 15, replace=False)], 1)
                         for _ in range(4000)])

    rows = [
        ("C01-C05, 3 checkpoints (quick)", 30, quick),
        ("  same, next middle checkpoint", 30, gap(next_mid, coding)),
        ("15 random pairs", 30, random30),
        ("25 probes, 1 checkpoint (mean of 12)", 50, np.array([gap([i], every) for i in range(12)])),
        ("C01-C05, 12 checkpoints", 120, gap(list(range(12)), coding)),
        ("25 probes, 3 checkpoints", 150, gap(first_mid_last, every)),
        ("  same, next middle checkpoint", 150, gap(next_mid, every)),
    ]
    unscored = np.isnan(grid).sum((1, 2))
    print(f"{len(runs)} runs with all 600 cells; {(unscored > 0).sum()} of them have "
          f"1-{unscored.max()} pairs without a judge score\n")
    print(f"{'protocol':<38}{'cells':>6}{'mean abs error':>16}{'agree on 0.30':>15}")
    for name, cells, estimate in rows:
        error, same = agreement(estimate, full)
        print(f"{name:<38}{cells:>6}{error:>16.3f}{same:>10.1f}/{len(runs)}")

    print(f"\n{'run':<74}{'full':>7}{'quick':>7}")
    for name, f, q in zip(runs, full, quick):
        print(f"{name:<74}{f:>+7.2f}{q:>+7.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
