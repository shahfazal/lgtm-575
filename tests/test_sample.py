from pipeline.sample import stratified_sample


def _rows(*specs):
    # ("bug", 1) -> {"comment_type": "bug", "id": 1}
    return [{"comment_type": ct, "id": i} for ct, i in specs]


def test_takes_per_class_from_each_category():
    rows = _rows(
        ("bug", 1), ("bug", 2), ("bug", 3),
        ("security", 4), ("security", 5),
        ("performance", 6),
    )
    out = stratified_sample(rows, per_class=2)
    ids = lambda ct: [r["id"] for r in out if r["comment_type"] == ct]
    assert ids("bug") == [1, 2]        # first two, in input order (deterministic)
    assert ids("security") == [4, 5]
    assert ids("performance") == [6]   # only one available, take it, no crash
    assert len(out) == 5


def test_balanced_input_returns_per_class_times_categories():
    rows = _rows(("bug", 1), ("bug", 2), ("security", 3), ("security", 4))
    assert len(stratified_sample(rows, per_class=2)) == 4
