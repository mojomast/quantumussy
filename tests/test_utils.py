import math

import pytest

from quantum.utils import approximate_eigenvalues, matrix_multiply


class TestApproximateEigenvalues:
    def test_identity_2x2(self):
        matrix = [[1.0, 0.0], [0.0, 1.0]]
        ev = approximate_eigenvalues(matrix)
        assert len(ev) == 2
        assert math.isclose(ev[0], 1.0, rel_tol=1e-3)
        assert math.isclose(ev[1], 1.0, rel_tol=1e-3)

    def test_diagonal_matrix(self):
        matrix = [[3.0, 0.0], [0.0, 1.0]]
        ev = approximate_eigenvalues(matrix)
        assert math.isclose(max(ev), 3.0, rel_tol=1e-3)
        assert math.isclose(min(ev), 1.0, rel_tol=1e-3)

    def test_symmetric_matrix(self):
        matrix = [[2.0, 1.0], [1.0, 2.0]]
        ev = approximate_eigenvalues(matrix)
        assert len(ev) == 2
        assert math.isclose(max(ev), 3.0, rel_tol=1e-3)
        assert math.isclose(min(ev), 1.0, rel_tol=1e-3)

    def test_zero_matrix(self):
        matrix = [[0.0, 0.0], [0.0, 0.0]]
        ev = approximate_eigenvalues(matrix)
        assert all(v == 0.0 for v in ev)

    def test_1x1_matrix(self):
        matrix = [[5.0]]
        ev = approximate_eigenvalues(matrix)
        assert len(ev) == 1
        assert math.isclose(ev[0], 5.0, rel_tol=1e-6)

    def test_3x3_matrix(self):
        matrix = [
            [2.0, -1.0, 0.0],
            [-1.0, 2.0, -1.0],
            [0.0, -1.0, 2.0],
        ]
        ev = approximate_eigenvalues(matrix)
        assert len(ev) == 3
        assert all(v >= 0.0 for v in ev)

    def test_non_square_not_tested(self):
        # Only square matrices are expected
        pass


class TestMatrixMultiply:
    def test_identity(self):
        a = [[1.0, 0.0], [0.0, 1.0]]
        b = [[2.0, 3.0], [4.0, 5.0]]
        result = matrix_multiply(a, b)
        assert result == b

    def test_2x2(self):
        a = [[1.0, 2.0], [3.0, 4.0]]
        b = [[5.0, 6.0], [7.0, 8.0]]
        result = matrix_multiply(a, b)
        assert math.isclose(result[0][0], 19.0, rel_tol=1e-9)
        assert math.isclose(result[0][1], 22.0, rel_tol=1e-9)
        assert math.isclose(result[1][0], 43.0, rel_tol=1e-9)
        assert math.isclose(result[1][1], 50.0, rel_tol=1e-9)

    def test_rectangular(self):
        a = [[1.0, 2.0, 3.0]]
        b = [[4.0], [5.0], [6.0]]
        result = matrix_multiply(a, b)
        assert len(result) == 1
        assert len(result[0]) == 1
        assert math.isclose(result[0][0], 32.0, rel_tol=1e-9)
