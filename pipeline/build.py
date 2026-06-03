"""Build the stratified probe set and write it to data/probe_set.json.

Run: python -m pipeline.build

Loads Python rows from the local parquet (pipeline.load), stratifies them
(pipeline.sample), and writes the result for the teacher and base-model probes.
"""
import json
import os
import sys
from collections import Counter

from pipeline.load import CATEGORIES, load_python_pool
from pipeline.sample import stratified_sample

PER_CLASS = 4  # 4 each of 5 comment_types -> 20 rows
OUT = os.path.join("data", "probe_set.json")


def _log(msg):
    print(msg, file=sys.stderr, flush=True)


def main():
    pool = load_python_pool()
    sample = stratified_sample(pool, PER_CLASS)

    os.makedirs("data", exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(sample, f, indent=2)

    tally = Counter(r["comment_type"] for r in sample)
    repos = sorted(set(r["repo_name"] for r in sample))
    _log(f"\nwrote {len(sample)} rows to {OUT}")
    _log("  categories: " + ", ".join(f"{c}={tally.get(c, 0)}" for c in CATEGORIES))
    _log(f"  {len(repos)} distinct repos: {', '.join(r.split('/')[-1] for r in repos)}")


if __name__ == "__main__":
    main()
