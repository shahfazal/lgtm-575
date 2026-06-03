"""Load Python rows from a locally-downloaded codereview-bench parquet.

Download the parquet once to data/raw/ (see the command in build's error message
or the README), then this reads it directly: no network, no flaky API, fully
reproducible. Filters to Python rows within the comment-length cap and caps each
repo for diversity; pipeline.sample then picks the balanced per-category set.
"""
import glob
import sys
from collections import Counter, defaultdict

import pyarrow.parquet as pq

CATEGORIES = ("bug", "security", "performance", "refactor", "suggestion")
MAX_COMMENT_CHARS = 400
RAW_GLOB = "data/raw/**/*.parquet"
_FIELDS = (
    "before_code", "after_code", "diff_context", "reviewer_comment",
    "comment_type", "repo_name", "file_path",
)

_DOWNLOAD_HINT = (
    "no parquet under data/raw/. Download it once with:\n"
    "  hf download ronantakizawa/codereview-bench "
    "data/comment-generation/train/train-00000-of-00001.parquet "
    "--repo-type dataset --local-dir data/raw"
)


def _log(msg):
    print(msg, file=sys.stderr, flush=True)


def load_python_pool(max_per_repo=2):
    matches = glob.glob(RAW_GLOB, recursive=True)
    if not matches:
        raise FileNotFoundError(_DOWNLOAD_HINT)
    path = matches[0]
    _log(f"reading {path}")

    table = pq.read_table(path, columns=list(_FIELDS) + ["language"])
    rows = table.to_pylist()
    _log(f"  {len(rows):>6} total rows in parquet")

    py = [r for r in rows if r.get("language") == "Python"]
    _log(f"  {len(py):>6} Python rows")

    usable = [r for r in py if len(r.get("reviewer_comment") or "") <= MAX_COMMENT_CHARS]
    _log(f"  {len(usable):>6} within the {MAX_COMMENT_CHARS}-char comment cap")
    _log(f"         full Python category mix: {dict(Counter(r['comment_type'] for r in usable))}")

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
