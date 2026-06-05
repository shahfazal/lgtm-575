"""Metric #2: issue-category match.

Classify a haiku's comment_type with a zero-shot classifier, compare to the
source review's label, and score the set with macro-F1 (so the ~76%-suggestion
skew can't be gamed by always guessing the majority class). The heavy model
import is lazy, so the pure logic (`macro_f1`) is testable without it.

Headline scores on 4 collapsed classes (refactor and suggestion both fold into
maintainability, the boundary the source labels cannot cleanly draw); the full 5
are kept for the diagnostic confusion matrix.
"""
CATEGORIES = ["bug", "security", "performance", "refactor", "suggestion"]
COLLAPSE = {"refactor": "maintainability", "suggestion": "maintainability"}

_classifier = None


def _get_classifier():
    global _classifier
    if _classifier is None:
        from transformers import pipeline

        _classifier = pipeline(
            "zero-shot-classification", model="facebook/bart-large-mnli"
        )
    return _classifier


def classify(haiku, categories=CATEGORIES):
    """Zero-shot: which category is this haiku about? Returns the top label.

    Phrases each category as a hypothesis ("This is a code review about a bug
    issue.") and lets the NLI model pick the best-entailed one.
    """
    result = _get_classifier()(
        haiku,
        candidate_labels=categories,
        hypothesis_template="This is a code review about a {} issue.",
    )
    if isinstance(result, list):  # batch shape; we passed one string, take it
        result = result[0]
    return result["labels"][0]  # labels are sorted best-first


def collapse(label):
    """Map a 5-class label to the 4-class headline taxonomy."""
    return COLLAPSE.get(label, label)


def macro_f1(true_labels, pred_labels):
    """Macro-averaged F1: per-class F1, then averaged with every class weighted
    equally (so a rare class counts as much as a common one).

    For each class c:
      precision = TP / (TP + FP)   (of the ones called c, how many were c)
      recall    = TP / (TP + FN)   (of the real c, how many were caught)
      F1        = 2 * P * R / (P + R)
    A class with no predictions, no real instances, or P+R == 0 contributes 0.
    Average the per-class F1 over every class that appears.
    """
    classes = sorted(set(true_labels) | set(pred_labels))
    f1s = []
    for c in classes:
        tp = sum(1 for t, p in zip(true_labels, pred_labels) if t == c and p == c)
        fp = sum(1 for t, p in zip(true_labels, pred_labels) if p == c and t != c)
        fn = sum(1 for t, p in zip(true_labels, pred_labels) if t == c and p != c)
        precision = tp / (tp + fp) if (tp + fp) else 0
        recall = tp / (tp + fn) if (tp + fn) else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0
        f1s.append(f1)
    return sum(f1s) / len(f1s) if f1s else 0.0
