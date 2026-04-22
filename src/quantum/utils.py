"""Utility functions for matrix math and common operations."""

from __future__ import annotations

import math
from typing import List


def approximate_eigenvalues(matrix: List[List[float]], iterations: int = 20) -> List[float]:
    """Power iteration to approximate eigenvalues of a symmetric matrix."""
    dim = len(matrix)
    values: List[float] = []
    m = [row[:] for row in matrix]

    for k in range(min(dim, 4)):  # Approximate top 4 eigenvalues
        # Use a basis vector as initial guess to avoid nullspace issues after deflation
        vec = [1.0 if i == k else 0.0 for i in range(dim)]
        for _ in range(iterations):
            new_vec = [sum(m[i][j] * vec[j] for j in range(dim)) for i in range(dim)]
            norm = math.sqrt(sum(v ** 2 for v in new_vec))
            if norm == 0:
                break
            vec = [v / norm for v in new_vec]

        av = [sum(m[i][j] * vec[j] for j in range(dim)) for i in range(dim)]
        eig = sum(vec[i] * av[i] for i in range(dim))
        values.append(max(0.0, eig))

        for i in range(dim):
            for j in range(dim):
                m[i][j] -= eig * vec[i] * vec[j]

    return values


def matrix_multiply(a: List[List[float]], b: List[List[float]]) -> List[List[float]]:
    """Multiply two matrices."""
    rows_a = len(a)
    cols_a = len(a[0])
    cols_b = len(b[0])
    result = [[0.0] * cols_b for _ in range(rows_a)]
    for i in range(rows_a):
        for j in range(cols_b):
            for k in range(cols_a):
                result[i][j] += a[i][k] * b[k][j]
    return result
