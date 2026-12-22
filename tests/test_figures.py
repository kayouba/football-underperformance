"""Tests des petits calculs des figures."""

from src import figures


def test_sur_100_fait_toujours_100():
    for parts in ([0.355, 0.5315, 0.0942, 0.0193], [1 / 3] * 3, [0.376, 0.2215, 0.4025], [1.0]):
        n = figures._sur_100(parts)
        assert sum(n) == 100 and all(abs(a - 100 * b) < 1 for a, b in zip(n, parts))
