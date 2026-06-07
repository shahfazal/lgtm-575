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


def test_dict_floors_take_a_different_count_per_category():
    rows = _rows(
        ("bug", 1), ("bug", 2), ("bug", 3),
        ("security", 4), ("security", 5),
        ("suggestion", 6), ("suggestion", 7), ("suggestion", 8),
    )
    out = stratified_sample(rows, {"bug": 2, "security": 1, "suggestion": 3})
    ids = lambda ct: [r["id"] for r in out if r["comment_type"] == ct]
    assert ids("bug") == [1, 2]          # floor 2, first two in order
    assert ids("security") == [4]        # floor 1
    assert ids("suggestion") == [6, 7, 8]
    assert len(out) == 6


def test_dict_floors_omitted_category_contributes_nothing():
    rows = _rows(("bug", 1), ("performance", 2), ("performance", 3))
    out = stratified_sample(rows, {"bug": 5})  # performance not in the dict
    assert [r["id"] for r in out] == [1]       # only bug survives, floor caps at available
