"""
Vector math, written out with NumPy for learning and verification.

ChromaDB computes cosine distance internally during search (Phase 8). These
functions compute the same quantities by hand, so we can check Chroma's
numbers and see exactly what "similarity" means.

    cosine_similarity(A, B) = (A · B) / (‖A‖ × ‖B‖)
    cosine_distance(A, B)   = 1 − cosine_similarity(A, B)     <- what Chroma returns

For L2-normalised vectors (‖v‖ = 1, which our embeddings are) the
denominator is 1, so cosine similarity is just the dot product.
"""

import numpy as np


def l2_norm(vector: np.ndarray) -> float:
    """Length of a vector: sqrt(v1² + v2² + ... + vn²)."""
    return float(np.sqrt(np.sum(vector**2)))


def dot_product(a: np.ndarray, b: np.ndarray) -> float:
    """a1·b1 + a2·b2 + ... + an·bn"""
    return float(np.sum(a * b))


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """
    Cosine of the angle between two vectors: 1 = same direction (same meaning),
    0 = unrelated, -1 = opposite. Ignores vector length, only compares direction.
    """
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"Vectors must have the same shape, got {a.shape} and {b.shape}")
    norms = l2_norm(a) * l2_norm(b)
    if norms == 0:
        raise ValueError("Cosine similarity is undefined for a zero vector")
    return dot_product(a, b) / norms


def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    """What ChromaDB returns for a collection with hnsw:space = "cosine". 0 = identical, 2 = opposite."""
    return 1.0 - cosine_similarity(a, b)


def cosine_similarity_matrix(vectors: np.ndarray) -> np.ndarray:
    """
    Similarity of every vector with every other: result[i][j] = cos(vectors[i], vectors[j]).
    Done for all pairs at once with one matrix multiplication after normalising rows.
    """
    vectors = np.asarray(vectors, dtype=np.float64)
    unit = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    return unit @ unit.T
