"""Metric #3 on the loop: measure relevance, and whether the revision loop
preserved it.

Run: .venv/bin/python -m scripts.judge_relevance

Reads the one-shot drafts (teacher_probe.json) and the looped finals
(teacher_loop.json), embeds each haiku against its source review, and reports:
  1. the shuffle-floor discrimination (is the metric measuring signal or vocab?)
  2. per-row draft-vs-final relevance (did chasing 5-7-5 damage the issue?)

This is the number that replaces eyeballing "relevance held."
"""
import json
import sys

from harness.overlap import discrimination, similarity_matrix

DRAFTS = "data/teacher_probe.json"
FINALS = sys.argv[1] if len(sys.argv) > 1 else "data/teacher_loop.json"


def _diagonal(matrix):
    return [matrix[i][i] for i in range(len(matrix))]


def main():
    with open(DRAFTS) as f:
        drafts = json.load(f)
    with open(FINALS) as f:
        finals = json.load(f)

    reviews = [r["reviewer_comment"] for r in finals]
    assert [r["reviewer_comment"] for r in drafts] == reviews, "draft/final rows misaligned"
    draft_haikus = [r["haiku"] for r in drafts]
    final_haikus = [r["haiku"] for r in finals]

    draft_m = similarity_matrix(draft_haikus, reviews)
    final_m = similarity_matrix(final_haikus, reviews)

    d = discrimination(final_m)
    print("=== metric #3 validity (final haikus vs reviews) ===")
    print(f"  real pairs mean:   {d['real_mean']:.3f}")
    print(f"  shuffle floor:     {d['shuffle_mean']:.3f}")
    print(f"  gap (real signal): {d['gap']:.3f}   <- big gap = metric works; tiny = mostly vocab")
    print()

    draft_sim = _diagonal(draft_m)
    final_sim = _diagonal(final_m)
    print("=== per-row: did the loop preserve relevance to the source review? ===")
    drops = 0
    for i, r in enumerate(finals):
        ds, fs = draft_sim[i], final_sim[i]
        delta = fs - ds
        flag = "  <-- dropped" if delta < -0.05 else ""
        if delta < -0.05:
            drops += 1
        repo = r["repo_name"].split("/")[-1]
        print(f"  [{i + 1:>2}] draft={ds:.2f}  final={fs:.2f}  delta={delta:+.2f}{flag}  ({r['comment_type']} :: {repo})")

    print()
    print(f"mean similarity: draft {sum(draft_sim) / len(draft_sim):.3f}  ->  final {sum(final_sim) / len(final_sim):.3f}")
    print(f"{drops}/{len(finals)} rows lost meaningful relevance through the loop (delta < -0.05)")


if __name__ == "__main__":
    main()
