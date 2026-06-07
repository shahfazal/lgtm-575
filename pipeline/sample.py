"""Pure selection logic for the probe set: pick a balanced set across
comment_type. No I/O here (fetch handles that), so it is easy to unit-test.
"""

from collections import defaultdict

def stratified_sample(rows, per_class, max_per_repo=None):
    """Pick up to `per_class` rows from each comment_type.

    rows: list of dicts, each with a "comment_type" key (and "repo_name" when
        max_per_repo is set).
    per_class: either an int (take the same count from every category) or a
        dict mapping comment_type to its own count (per-category floors, used
        for the floored-middle held-out set). A category absent from the dict
        contributes nothing.
    max_per_repo: if set, no single repo contributes more than this many rows
        WITHIN a category (the diversity guard, applied per category so the
        majority class cannot crowd a repo's budget out from under the
        minorities). None means no per-repo limit.

    Returns a flat list of selected rows. For each category, walk its rows in
    input order (deterministic, no randomness) and take up to its target,
    skipping rows from repos that have hit max_per_repo within that category.
    A category with fewer eligible rows than its target contributes all it has.
    """

    def cap_for(comment_type):
        if isinstance(per_class, dict):
            return per_class.get(comment_type, 0)
        return per_class

    # group by comment_type, preserving input order within each category
    grouped = defaultdict(list)
    for r in rows:
        grouped[r["comment_type"]].append(r)

    out = []
    for ct, group in grouped.items():
        target = cap_for(ct)
        per_repo = defaultdict(int)
        taken = 0
        for r in group:
            if taken >= target:
                break
            if max_per_repo is not None:
                repo = r.get("repo_name")
                if per_repo[repo] >= max_per_repo:
                    continue
                per_repo[repo] += 1
            out.append(r)
            taken += 1
    return out
