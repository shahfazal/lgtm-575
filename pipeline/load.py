"""Load Python rows from a locally-downloaded codereview-bench parquet.

Download the parquet once to data/raw/ (see the command in build's error message
or the README), then this reads it directly: no network, no flaky API, fully
reproducible. Filters to Python rows within the comment-length cap and caps each
repo for diversity; pipeline.sample then picks the balanced per-category set.
"""
import os
import sys
from collections import Counter, defaultdict

import pyarrow.parquet as pq

CATEGORIES = ("bug", "security", "performance", "refactor", "suggestion")
MAX_COMMENT_CHARS = 400
# Explicit per-split paths. The earlier glob matched any parquet under data/raw,
# which became ambiguous once the test split was also downloaded; name the split.
SPLIT_PATHS = {
    "train": "data/raw/data/comment-generation/train/train-00000-of-00001.parquet",
    "test": "data/raw/data/comment-generation/test/test-00000-of-00001.parquet",
}
_FIELDS = (
    "before_code", "after_code", "diff_context", "reviewer_comment",
    "comment_type", "repo_name", "file_path",
)


def _download_hint(split):
    rel = SPLIT_PATHS[split].split("data/raw/", 1)[-1]
    return (
        f"no {split} parquet at {SPLIT_PATHS[split]}. Download it once with:\n"
        f"  hf download ronantakizawa/codereview-bench {rel} "
        "--repo-type dataset --local-dir data/raw"
    )


def _log(msg):
    print(msg, file=sys.stderr, flush=True)


def load_python_pool(split="train", max_per_repo=2):
    if split not in SPLIT_PATHS:
        raise ValueError(f"unknown split {split!r}; expected one of {tuple(SPLIT_PATHS)}")
    path = SPLIT_PATHS[split]
    if not os.path.exists(path):
        raise FileNotFoundError(_download_hint(split))
    _log(f"reading {path}")

    table = pq.read_table(path, columns=list(_FIELDS) + ["language"])
    rows = table.to_pylist()
    _log(f"  {len(rows):>6} total rows in parquet")

    py = [r for r in rows if r.get("language") == "Python"]
    _log(f"  {len(py):>6} Python rows")

    usable = [r for r in py if len(r.get("reviewer_comment") or "") <= MAX_COMMENT_CHARS]
    _log(f"  {len(usable):>6} within the {MAX_COMMENT_CHARS}-char comment cap")
    _log(f"         full Python category mix: {dict(Counter(r['comment_type'] for r in usable))}")

    # max_per_repo=None returns the uncapped usable pool; callers that need a
    # per-category diversity guard (the full draw) apply it inside the
    # stratified draw instead, so the majority class cannot eat a repo's budget.
    if max_per_repo is None:
        pool = [{k: r.get(k) for k in _FIELDS} for r in usable]
        repos = len(set(r["repo_name"] for r in pool))
        _log(f"  {len(pool):>6} usable rows, uncapped, across {repos} repos")
        return pool

    pool = []
    per_repo = defaultdict(int)
    for r in usable:
        repo = r.get("repo_name")
        if per_repo[repo] >= max_per_repo:
            continue
        pool.append({k: r.get(k) for k in _FIELDS})
        per_repo[repo] += 1
    _log(f"  {len(pool):>6} after per-repo cap ({max_per_repo}/repo) across {len(per_repo)} repos")
    _log(f"         capped category mix: {dict(Counter(r['comment_type'] for r in pool))}")
    return pool
