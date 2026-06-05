"""Metric #2 on the loop output: classify each haiku's category, compare to the
source review's comment_type, and score with macro-F1 against the majority-class
baseline. Prints the 5-class diagnostic confusion matrix and the 4-class headline.

Run: .venv/bin/python -m scripts.judge_category
"""
import json
from collections import Counter

from harness.category import CATEGORIES, classify, collapse, macro_f1

HAIKUS = "data/teacher_loop.json"


def main():
    with open(HAIKUS) as f:
        rows = json.load(f)

    print(f"classifying {len(rows)} haikus with bart-mnli (first run downloads ~1.6GB) ...")
    true5 = [r["comment_type"] for r in rows]
    pred5 = []
    for i, r in enumerate(rows, 1):
        label = classify(r["haiku"])
        pred5.append(label)
        hit = "OK" if label == r["comment_type"] else ""
        print(f"  [{i:>2}] true={r['comment_type']:<11} pred={label:<11} {hit}")

    print("\n5-class confusion (rows = true, cols = pred):")
    print("             " + "".join(f"{c[:4]:>6}" for c in CATEGORIES))
    for tc in CATEGORIES:
        counts = [sum(1 for t, p in zip(true5, pred5) if t == tc and p == pc) for pc in CATEGORIES]
        print(f"  {tc:<11}" + "".join(f"{n:>6}" for n in counts))

    true4 = [collapse(t) for t in true5]
    pred4 = [collapse(p) for p in pred5]
    real = macro_f1(true4, pred4)
    majority = Counter(true4).most_common(1)[0][0]
    baseline = macro_f1(true4, [majority] * len(true4))

    print("\n=== headline: 4-class macro-F1 ===")
    print(f"  classifier:                  {real:.3f}")
    print(f"  majority baseline ({majority}):  {baseline:.3f}")
    print(f"  gap over baseline:           {real - baseline:+.3f}")


if __name__ == "__main__":
    main()
