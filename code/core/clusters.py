"""(k, m)-clusters: k-sets of teams with at least m internal matches.

Everything is exhaustive over all C(n, k) subsets, vectorised with numpy.
"""
from __future__ import annotations

from functools import lru_cache
from itertools import combinations

import numpy as np


def adjacency(n: int, edges) -> np.ndarray:
    a = np.zeros((n, n), dtype=np.uint8)
    for u, v in edges:
        a[u, v] = a[v, u] = 1
    return a


@lru_cache(maxsize=None)
def _subsets(n: int, k: int) -> np.ndarray:
    return np.array(list(combinations(range(n), k)), dtype=np.int16)


def internal_edges(adj: np.ndarray, k: int) -> np.ndarray:
    """Number of internal edges of every k-subset, in combinations() order."""
    s = _subsets(adj.shape[0], k)
    e = np.zeros(len(s), dtype=np.uint8)
    for i in range(k):
        for j in range(i + 1, k):
            e += adj[s[:, i], s[:, j]]
    return e


def histogram(adj: np.ndarray, k: int) -> np.ndarray:
    """h[m] = number of k-subsets with exactly m internal edges, m = 0..C(k,2)."""
    return np.bincount(internal_edges(adj, k), minlength=k * (k - 1) // 2 + 1)


def per_team(adj: np.ndarray, k: int, m: int) -> np.ndarray:
    """c[v] = number of (k, m)-clusters (>= m internal edges) containing team v."""
    n = adj.shape[0]
    s = _subsets(n, k)[internal_edges(adj, k) >= m]
    return np.bincount(s.ravel(), minlength=n)


def max_density(adj: np.ndarray, k: int) -> int:
    return int(internal_edges(adj, k).max())


def turan(k: int) -> int:
    """Most edges a triangle-free graph on k vertices can have."""
    return k * k // 4


def triangles(adj: np.ndarray) -> int:
    a = adj.astype(np.int64)
    return int(np.trace(a @ a @ a) // 6)
