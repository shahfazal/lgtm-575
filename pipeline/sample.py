"""Pure selection logic for the probe set: pick a balanced set across
comment_type. No I/O here (fetch handles that), so it is easy to unit-test.
"""

from collections import defaultdict

def stratified_sample(rows, per_class):
    """Pick up to `per_class` rows from each comment_type.

    rows: list of dicts, each with a "comment_type" key.
    per_class: how many to take from each category.

    Returns a flat list of selected rows. For each category, take the first
    `per_class` rows in input order (deterministic, no randomness). A category
    with fewer than `per_class` rows contributes all the rows it has.
    """

    # group by comment_type
    grouped = defaultdict(list)
    for r in rows:
        grouped[r["comment_type"]].append(r)
    
    # return per_class rows
    return [row for group in grouped.values() for row in group[:per_class]]
