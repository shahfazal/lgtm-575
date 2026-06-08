"""Score a set of haiku candidates with all three metrics.

The canonical scorer for the base-model floor and the fine-tuned eval:
the SAME code runs on both so the comparison is valid (bench-drop discipline).

Run: .venv/bin/python -m scripts.score data/base_floor_haikus.json
"""
import json
import sys
from collections import Counter

from harness.category import CATEGORIES, classify, collapse, macro_f1
from harness.overlap import discrimination, similarity_matrix
from harness.syllables import is_valid_haiku


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "data/base_floor_haikus.json"
    rows = json.load(open(path))
    n = len(rows)
    haikus = [r["haiku"] for r in rows]
    reviews = [r["reviewer_comment"] for r in rows]
    print(f"scoring {n} haikus from {path}\n", flush=True)

    # metric #1: form
    n_valid = sum(1 for h in haikus if is_valid_haiku(h).valid)
    print(f"=== metric #1 (form) ===")
    print(f"  valid 5-7-5: {n_valid}/{n} ({100 * n_valid / n:.0f}%)\n", flush=True)

    # metric #3: relevance (vs the source review), with the shuffle floor
    m = similarity_matrix(haikus, reviews)
    d = discrimination(m)
    print(f"=== metric #3 (relevance) ===")
    print(f"  real-pair mean: {d['real_mean']:.3f}")
    print(f"  shuffle floor:  {d['shuffle_mean']:.3f}")
    print(f"  gap:            {d['gap']:.3f}\n", flush=True)

    # metric #2: category match (bart-mnli; first local run downloads ~1.6GB)
    print(f"=== metric #2 (category) === classifying {n} with bart-mnli ...", flush=True)
    true5 = [r["comment_type"] for r in rows]
    pred5 = []
    for i, h in enumerate(haikus, 1):
        pred5.append(classify(h))
        if i % 20 == 0:
            print(f"  ... {i}/{n}", flush=True)
    true4 = [collapse(t) for t in true5]
    pred4 = [collapse(p) for p in pred5]
    real = macro_f1(true4, pred4)
    majority = Counter(true4).most_common(1)[0][0]
    baseline = macro_f1(true4, [majority] * n)
    print(f"  4-class macro-F1:        {real:.3f}")
    print(f"  majority baseline ({majority}): {baseline:.3f}")
    print(f"  gap over baseline:       {real - baseline:+.3f}")
    print("\n  5-class confusion (rows = true, cols = pred):")
    print("             " + "".join(f"{c[:4]:>6}" for c in CATEGORIES))
    for tc in CATEGORIES:
        counts = [sum(1 for t, p in zip(true5, pred5) if t == tc and p == pc)
                  for pc in CATEGORIES]
        print(f"  {tc:<11}" + "".join(f"{x:>6}" for x in counts))


if __name__ == "__main__":
    main()
