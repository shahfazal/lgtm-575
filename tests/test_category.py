from harness.category import macro_f1


def test_macro_f1_averages_per_class():
    true = ["bug", "bug", "bug", "security"]
    pred = ["bug", "bug", "security", "security"]
    # bug:      TP=2, FP=0, FN=1 -> P=1.0, R=2/3 -> F1 = 0.8
    # security: TP=1, FP=1, FN=0 -> P=0.5, R=1.0 -> F1 = 0.6667
    # macro = (0.8 + 0.6667) / 2 = 0.73333
    assert abs(macro_f1(true, pred) - 0.73333) < 1e-4


def test_perfect_prediction_is_one():
    true = ["bug", "security", "performance"]
    assert abs(macro_f1(true, true) - 1.0) < 1e-9
