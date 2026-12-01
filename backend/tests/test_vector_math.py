"""Cosine similarity by hand — including the worked example from the technical guide (Phase 8)."""

import numpy as np
import pytest

from app.utils.vector_math import (
    cosine_distance,
    cosine_similarity,
    cosine_similarity_matrix,
    dot_product,
    l2_norm,
)

# Technical-guide worked example: a query, a leave-policy chunk and a parking-policy chunk.
Q = np.array([0.6, 0.8, 0.0])
A = np.array([0.5, 0.7, 0.1])
B = np.array([0.0, 0.2, 0.9])


def test_readme_worked_example():
    assert dot_product(Q, A) == pytest.approx(0.86)
    assert l2_norm(Q) == pytest.approx(1.0)
    assert l2_norm(A) == pytest.approx(0.866, abs=1e-3)
    assert cosine_similarity(Q, A) == pytest.approx(0.993, abs=1e-3)   # very similar
    assert cosine_similarity(Q, B) == pytest.approx(0.174, abs=1e-3)   # not similar


def test_distance_is_one_minus_similarity():
    assert cosine_distance(Q, A) == pytest.approx(1 - 0.993, abs=1e-3)


@pytest.mark.parametrize(
    "a,b,expected",
    [
        ([1, 0], [1, 0], 1.0),     # same direction
        ([1, 0], [0, 1], 0.0),     # perpendicular = unrelated
        ([1, 0], [-1, 0], -1.0),   # opposite
        ([1, 2], [10, 20], 1.0),   # length doesn't matter, only direction
    ],
)
def test_cosine_basics(a, b, expected):
    assert cosine_similarity(np.array(a), np.array(b)) == pytest.approx(expected)


def test_for_unit_vectors_cosine_equals_dot_product():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=384), rng.normal(size=384)
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    assert cosine_similarity(a, b) == pytest.approx(dot_product(a, b))


def test_errors():
    with pytest.raises(ValueError, match="same shape"):
        cosine_similarity(np.ones(3), np.ones(4))
    with pytest.raises(ValueError, match="zero vector"):
        cosine_similarity(np.zeros(3), np.ones(3))


def test_similarity_matrix():
    matrix = cosine_similarity_matrix(np.array([Q, A, B]))
    assert matrix.shape == (3, 3)
    assert np.allclose(np.diag(matrix), 1.0)
    assert np.allclose(matrix, matrix.T)
    assert matrix[0, 1] == pytest.approx(cosine_similarity(Q, A))
