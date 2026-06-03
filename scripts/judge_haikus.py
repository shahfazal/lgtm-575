"""Run metric #1 (syllable validity) over the teacher's haiku candidates.

Run: .venv/bin/python scripts/judge_haikus.py

Reads data/teacher_probe.json, scores each haiku with is_valid_haiku, and
prints per-haiku line counts + validity plus the aggregate 5-7-5 pass rate.
This is the harness checking the teacher, no eyeballing.
"""
import json

from harness.syllables import is_valid_haiku

PROBE = "data/teacher_probe.json"


def main():
    with open(PROBE) as f:
        rows = json.load(f)

    n_valid = 0
    for i, row in enumerate(rows, 1):
        haiku = row["haiku"]
        result = is_valid_haiku(haiku)
        if result.valid:
            n_valid += 1
        mark = "PASS" if result.valid else "fail"
        repo = row["repo_name"].split("/")[-1]
        print(f"\n[{i:>2}] {mark}  counts={result.counts}  ({row['comment_type']} :: {repo})")
        for line in haiku.splitlines():
            if line.strip():
                print(f"      {line}")
        if result.low_confidence:
            print(f"      low-confidence tokens: {result.low_confidence}")

    pct = 100 * n_valid / len(rows) if rows else 0
    print(f"\n=== {n_valid}/{len(rows)} valid 5-7-5 ({pct:.0f}%) ===")


if __name__ == "__main__":
    main()
