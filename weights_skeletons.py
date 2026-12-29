"""Exhaustive test of non-negative coefficients of theta_M in x - 1 on small skeletons with parallel edges.

The patterns of roots depend only on which pairs are joined; the multiplicities enter as exponents.
usage: python weights_skeletons.py
"""
from itertools import combinations, product

import numpy as np

from weights_large import inner, order_of


def patterns(n, edges):
    """root patterns up to renaming colours, first root fixed: number of colours and inner product per edge"""
    adj = [dict() for _ in range(n)]
    for u, v in edges:
        adj[u][v] = adj[v][u] = 1
    order = order_of(n, adj)
    chosen = {order[0]: (0, 1)}
    found = []

    def search(i, used):
        if i == n:
            found.append((used, [inner(chosen[u], chosen[v]) for u, v in edges]))
            return
        w = order[i]
        for r in list(combinations(range(used), 2)) + [(a, used) for a in range(used)] + [(used, used + 1)]:
            if all(inner(r, chosen[u]) for u in adj[w] if u in chosen):
                chosen[w] = r
                search(i + 1, max(used, r[1] + 1))
                del chosen[w]

    search(1, 2)
    return found


def falling(k, size):
    """(x-2)(x-3)...(x-k+1) as coefficients in xi = x - 1"""
    c = [1]
    for j in range(1, k - 1):
        c = [(c[i - 1] if i else 0) - j * (c[i] if i < len(c) else 0) for i in range(len(c) + 1)]
    return c + [0] * (size - len(c))


def test(name, n, edges, top):
    edges = list(edges)
    found = patterns(n, edges)
    size = n + 1
    values = np.array([v for _, v in found])
    colours = np.array([falling(k, size) for k, _ in found], dtype=np.int64)
    two = (np.abs(values) == 2).astype(np.int64).T
    negative = (values < 0).astype(np.int64).T
    multiplicities = np.array([m for m in product(range(1, top + 1), repeat=len(edges))
                               if all(sum(m[i] for i, e in enumerate(edges) if v in e) % 2 == 0 for v in range(n))],
                              dtype=np.int64)
    assert int(multiplicities.sum(axis=1).max()) + len(found).bit_length() < 62
    bad, smallest = 0, None
    for start in range(0, len(multiplicities), 2000):
        m = multiplicities[start:start + 2000]
        weight = (np.int64(1) << (m @ two)) * (1 - 2 * ((m @ negative) & 1))
        theta = weight @ colours
        worst = theta.min(axis=1)
        bad += int((worst < 0).sum())
        if (worst < 0).any():
            i = int(worst.argmin())
            print("   counterexample", dict(zip(edges, m[i].tolist())), theta[i].tolist())
    print(f"{name}: multiplicities up to {top}, {len(multiplicities)} even graphs, {len(found)} patterns, "
          f"with a negative coefficient: {bad}", flush=True)


if __name__ == "__main__":
    test("K4", 4, combinations(range(4), 2), 8)
    test("K4 with one edge subdivided twice over", 5, [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 4), (4, 3), (2, 3)], 4)
    test("K5", 5, combinations(range(5), 2), 4)
    test("wheel with 4 spokes", 5, [(0, 1), (0, 2), (0, 3), (0, 4), (1, 2), (2, 3), (3, 4), (4, 1)], 5)
    test("K_{3,3}", 6, [(a, b) for a in range(3) for b in range(3, 6)], 4)
    test("prism", 6, [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3), (0, 3), (1, 4), (2, 5)], 4)
    test("octahedron", 6, [e for e in combinations(range(6), 2) if e not in ((0, 1), (2, 3), (4, 5))], 3)
