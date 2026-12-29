"""Exact -I3 of three regions of two qubits against the leading formula.

Prediction for tau = 1/2 + s / log n, regions A, B, C of fixed size:
    -I3 / (lambda^4 n^-tau) -> E / 2 - e^-s Z,
    E = sum over regions b and qubits i in b of s_{i d} s_{i d'},  s_{i d} = sum_{j in d} G_ij^2,
    Z = sum over pairs of regions (a, b), third region c, i in a, i' in b of g_{ii'} q_{ii'},
    g_{ii'} = n^-1/2 sum_{j outside all three} G_ij G_i'j,   q_{ii'} = sum_{j in c} G_ij G_i'j.
"""
from itertools import combinations
from math import log, sqrt

import numpy as np

import transition as T

REGIONS = ((0, 1), (2, 3), (4, 5))
for size in (4, 6):
    T.STRINGS[size] = T.paulis(size)


def minus_I3(G, lam):
    d = {}
    for k in (1, 2, 3):
        for c in combinations(range(3), k):
            d[c] = T.deficit(sum((REGIONS[i] for i in c), ()), G, lam)
    return d[(0,)] + d[(1,)] + d[(2,)] + d[(0, 1, 2)] - d[(0, 1)] - d[(0, 2)] - d[(1, 2)]


def draw(rng, n):
    G = rng.standard_normal((6, n))
    for i in range(6):
        G[i, i] = 0.0
        for j in range(i):
            G[i, j] = G[j, i]
    return G


def formula(G, s):
    n = G.shape[1]
    rest = np.ones(n, bool)
    rest[:6] = False
    E = 0.0
    for b in range(3):
        d, e = [REGIONS[x] for x in range(3) if x != b]
        for i in REGIONS[b]:
            E += np.sum(G[i, list(d)] ** 2) * np.sum(G[i, list(e)] ** 2)
    Z = 0.0
    for a, b in combinations(range(3), 2):
        c = list(REGIONS[3 - a - b])
        for i in REGIONS[a]:
            for k in REGIONS[b]:
                Z += (G[i, rest] @ G[k, rest]) / sqrt(n) * (G[i, c] @ G[k, c])
    return E / 2 - np.exp(-s) * Z


if __name__ == "__main__":
    rng = np.random.default_rng(4)
    print("three regions of two qubits: exact -I3 / (lambda^4 n^-tau) against the leading formula")
    for n in (10 ** 3, 10 ** 4, 10 ** 5):
        for tau in (0.35, 0.5, 0.8):
            G = draw(rng, n)
            lam = sqrt(tau * log(n) / n)
            exact = minus_I3(G, lam) / (lam ** 4 * n ** -tau)
            print(f"  n={n:>8} tau={tau}: exact {exact:10.4f}   formula {formula(G, (tau - 0.5) * log(n)):10.4f}",
                  flush=True)
