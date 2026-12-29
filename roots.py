"""The general formula without multigraphs or colourings.  For a set T of q qubits,

    Z_v(T) = d/dx at x = 1 of  2^(-v) sum over V in T with |V| = v, and r : V -> roots(x),
             of  prod over c in T - V of  |sum_{a in V} G_ac r_a|^2 / 2,

where roots(x) are the x(x-1) vectors e_a - e_b (a != b) of R^x.  The derivative is taken of the
polynomial in x that agrees with the sum at the integers.

usage: python roots.py        compares with the multigraph sum of zsum.py and with the graph weights
"""
import random
from fractions import Fraction
from itertools import combinations, product

import numpy as np

from weights import GRAPHS, W
from zsum import Z


def roots(x):
    out = []
    for a in range(x):
        for b in range(x):
            if a != b:
                r = [0] * x
                r[a], r[b] = 1, -1
                out.append(r)
    return np.array(out, dtype=np.int64).reshape(len(out), x)


def derivative_at_one(values):
    """derivative at 1 of the polynomial with values[i] at x = i + 1"""
    n = len(values)
    total = Fraction(0)
    for j in range(1, n):                                # values[0] = 0: there are no roots at x = 1
        slope = Fraction(1, j)                           # derivative at node 0 of the j-th Lagrange basis
        for m in range(1, n):
            if m != j:
                slope *= Fraction(-m, j - m)
        total += slope * values[j]
    return total


def Z_roots(G, v):
    q = len(G)
    A = np.array(G, dtype=np.int64)
    values = []
    for x in range(1, 2 * v + 3):                        # the degree in x is at most 3v/2
        R = roots(x)
        total = 0
        if len(R):
            choice = np.array(list(product(range(len(R)), repeat=v)))
            stack = R[choice]                            # (assignments, v, x)
            for V in combinations(range(q), v):
                others = [c for c in range(q) if c not in V]
                vec = np.einsum("nvx,vc->ncx", stack, A[np.ix_(V, others)])
                total += sum(int(t) for t in np.prod((vec ** 2).sum(axis=2), axis=1))
        values.append(Fraction(total, 2 ** q))
    return derivative_at_one(values)


def graph_sum(edges, x):
    """sum over r : vertices -> positive roots of the product of <r_u, r_v> over the edges"""
    R = np.array([r for r in roots(x) if list(r).index(1) < list(r).index(-1)], dtype=np.int64)
    if not len(R):
        return 0
    gram = R @ R.T
    vertices = sorted({u for e in edges for u in e})
    letters = "abcdefgh"
    names = [letters[vertices.index(u)] + letters[vertices.index(w)] for u, w in edges]
    return int(np.einsum(",".join(names) + "->", *[gram] * len(edges), optimize=True))


if __name__ == "__main__":
    for name, g in GRAPHS.items():
        nv = len({u for e in g for u in e})
        values = [Fraction(graph_sum(g, x)) for x in range(1, 3 * nv // 2 + 3)]
        print(f"{name:18s} colourings {W(g):5d}   roots {derivative_at_one(values)}")
    rng = random.Random(5)
    for q in (4, 5, 6, 7):
        G = [[0] * q for _ in range(q)]
        for a, b in combinations(range(q), 2):
            G[a][b] = G[b][a] = rng.choice([-2, -1, 1, 2, 3])
        for v in range(1, q // 2 + 1):
            old, new = Z(G, v), Z_roots(G, v)
            print(f"q={q} v={v}: multigraph sum {float(old):.10g}   root formula {float(new):.10g}   "
                  f"{'agree' if abs(float(new) - float(old)) < 1e-6 else 'DIFFER'}", flush=True)
        if q // 2 + 1 <= 3:
            print(f"q={q} v={q // 2 + 1} (more hubs than q/2): root formula {Z_roots(G, q // 2 + 1)}")
