"""Draw the full-pass slices: the training-candidate pool and the held-out set.

Run: python -m pipeline.build_full

Two repo-disjoint slices, per D-010:
  - training pool: 200 rows, 40 per category, from the train split, with the 20
    probe rows (data/probe_set.json) excluded so they are not re-spent.
  - held-out set: 100 rows, floored-middle composition, from the test split,
    never touched by training.

The dataset's own train/test split is repo-disjoint (verified: zero shared
repos), so the two slices cannot leak into each other. Selection is pure and
deterministic (pipeline.sample); this script only does the I/O and exclusion.
"""
import json
import os
import sys
from collections import Counter

from pipeline.load import CATEGORIES, load_python_pool
from pipeline.sample import stratified_sample

TRAIN_PER_CLASS = 40  # 40 each of 5 -> 200 candidate rows
HELDOUT_FLOORS = {  # floored-middle: what the 2/repo cap allows in the test split
    "security": 12,
    "performance": 12,
    "refactor": 16,
    "bug": 20,
    "suggestion": 40,
}

PROBE = os.path.join("data", "probe_set.json")
TRAIN_OUT = os.path.join("data", "train_pool.json")
HELDOUT_OUT = os.path.join("data", "heldout_set.json")

# A row's identity across the source: unique, and stable across reloads.
_KEY_FIELDS = ("repo_name", "file_path", "reviewer_comment")


def _log(msg):
    print(msg, file=sys.stderr, flush=True)


def _key(row):
    return tuple(row.get(f) for f in _KEY_FIELDS)


def _tally(rows):
    t = Counter(r["comment_type"] for r in rows)
    repos = sorted(set(r["repo_name"] for r in rows))
    return t, repos


def _report(label, rows, out_path):
    tally, repos = _tally(rows)
    _log(f"\nwrote {len(rows)} rows to {out_path}")
    _log("  categories: " + ", ".join(f"{c}={tally.get(c, 0)}" for c in CATEGORIES))
    _log(f"  {len(repos)} distinct repos")


def main():
    # exclusion set: the 20 probe rows already spent on the teacher probe
    with open(PROBE) as f:
        probe_rows = json.load(f)
    spent = {_key(r) for r in probe_rows}
    _log(f"excluding {len(spent)} probe rows from the training draw")

    # training-candidate pool: train split, probe rows removed, 40/category,
    # with the diversity cap applied per category (2 rows/repo within a category)
    train_pool = load_python_pool(split="train", max_per_repo=None)
    fresh = [r for r in train_pool if _key(r) not in spent]
    _log(f"  {len(fresh)} train-pool rows remain after exclusion")
    train_sample = stratified_sample(fresh, TRAIN_PER_CLASS, max_per_repo=2)

    # held-out set: test split, floored-middle composition, same diversity cap
    test_pool = load_python_pool(split="test", max_per_repo=None)
    heldout_sample = stratified_sample(test_pool, HELDOUT_FLOORS, max_per_repo=2)

    os.makedirs("data", exist_ok=True)
    with open(TRAIN_OUT, "w") as f:
        json.dump(train_sample, f, indent=2)
    with open(HELDOUT_OUT, "w") as f:
        json.dump(heldout_sample, f, indent=2)

    _report("training pool", train_sample, TRAIN_OUT)
    _report("held-out set", heldout_sample, HELDOUT_OUT)

    # leakage guard: the two slices must share no repository
    train_repos = {r["repo_name"] for r in train_sample}
    heldout_repos = {r["repo_name"] for r in heldout_sample}
    overlap = train_repos & heldout_repos
    _log(f"\nleakage check: {len(overlap)} repos shared between the two slices "
         f"(expected 0)")
    if overlap:
        raise SystemExit(f"LEAKAGE: shared repos {sorted(overlap)}")


if __name__ == "__main__":
    main()
