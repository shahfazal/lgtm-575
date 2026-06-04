from harness.overlap import discrimination


def test_discrimination_separates_diagonal_from_offdiagonal():
    # Diagonal (real pairs) high, off-diagonal (mismatched pairs) low.
    matrix = [
        [0.9, 0.3, 0.2],
        [0.3, 0.8, 0.4],
        [0.1, 0.2, 0.7],
    ]
    d = discrimination(matrix)
    # diagonal: (0.9 + 0.8 + 0.7) / 3 = 0.8
    assert abs(d["real_mean"] - 0.8) < 1e-9
    # off-diagonal: (0.3 + 0.2 + 0.3 + 0.4 + 0.1 + 0.2) / 6 = 0.25
    assert abs(d["shuffle_mean"] - 0.25) < 1e-9
    assert abs(d["gap"] - 0.55) < 1e-9
