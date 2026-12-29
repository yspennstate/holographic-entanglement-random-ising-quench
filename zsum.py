"""One formula for every time.  For a set T of q qubits,

    J_T = sum_{v <= q//2}  alpha^(2v) lambda^(2(q-v)) (Z_v + o(1))      (odd q: tau > 1/2),

Z_1 = e_T / 2 and, for v >= 2, Z_v is a sum over
  V, a set of v qubits of T (the hubs),
  M, a connected multigraph on V without loops, all degrees even, with r <= q - v edges,
  an injective placing of the edges of M on qubits of T - V (the edge ab on c gives G_ac G_bc),
  and every qubit c of T - V left over gives sum_{a in V} G_ac^2.
The weight of M is (-1)^r c(M) / prod(multiplicities!), c(M) = derivative at x = 1 of the signed number of
colourings of the edges with x colours in which every vertex sees exactly two colours, with the sign
(-1)^(ceil(i/2) + ceil(j/2)) at a vertex that sees them on i and j of its edges.

usage: python zsum.py q[,q...] seed[,seed...]     (exact check with a correlation-free bath)
"""
import sys
from functools import lru_cache
from itertools import combinations, combinations_with_replacement, permutations, product
from math import factorial

import numpy as np
from mpmath import mp, mpf

import kparty as K

mp.dps = 90


def set_partitions(n):
    """block label of each of n items, labels in order of first use"""
    def grow(prefix, used):
        if len(prefix) == n:
            yield prefix
            return
        for b in range(used + 1):
            yield from grow(prefix + (b,), used + (b == used))
    yield from grow((), 0)


@lru_cache(maxsize=None)
def weight_of(v, edges):
    """(-1)^r c(M) / prod(multiplicities!) for the multigraph `edges` on vertices 0..v-1"""
    r = len(edges)
    total = 0
    for colour in set_partitions(r):
        k = max(colour) + 1
        if k < 2:
            continue
        sign = 1
        for u in range(v):
            split = {}
            for e, c in zip(edges, colour):
                if u in e:
                    split[c] = split.get(c, 0) + 1
            if len(split) != 2:
                break
            sign *= (-1) ** sum((d + 1) // 2 for d in split.values())
        else:
            total += sign * (-1) ** k * factorial(k - 2)      # d/dx binom(x,k) at 1, times k!
    mult = 1
    for e in set(edges):
        mult *= factorial(edges.count(e))
    return (-1) ** r * total / mult


@lru_cache(maxsize=None)
def multigraphs(v, r):
    """connected multigraphs with r edges on v labelled vertices, all degrees even, non-zero weight"""
    out = []
    for edges in combinations_with_replacement(list(combinations(range(v), 2)), r):
        degree = [sum(u in e for e in edges) for u in range(v)]
        if any(d == 0 or d % 2 for d in degree):
            continue
        reached = {0}
        for _ in range(v):
            reached |= {b for e in edges if set(e) & reached for b in e}
        if len(reached) == v and weight_of(v, edges):
            out.append((edges, weight_of(v, edges)))
    return out


def Z(G, v):
    q = len(G)
    if v == 1:
        return 0.5 * sum(np.prod([G[a][c] ** 2 for c in range(q) if c != a]) for a in range(q))
    total = 0.0
    for V in combinations(range(q), v):
        others = [c for c in range(q) if c not in V]
        pendant = {c: sum(G[a][c] ** 2 for a in V) for c in others}
        for r in range(v, q - v + 1):
            for edges, w in multigraphs(v, r):
                for place in permutations(others, r):
                    term = w
                    for (a, b), c in zip(edges, place):
                        term *= G[V[a]][c] * G[V[b]][c]
                    for c in others:
                        if c not in place:
                            term *= pendant[c]
                    total += term
    return total


if __name__ == "__main__":
    qs = [int(x) for x in sys.argv[1].split(",")]
    seeds = [int(x) for x in sys.argv[2].split(",")]
    for q, seed in product(qs, seeds):
        G, _ = K.draw(np.random.default_rng(seed), q, q + 1)
        inner = [[mpf(float(x)) for x in row] for row in G]
        parts = [Z(G, v) for v in range(1, q // 2 + 1)]
        a = mpf("0.0001")
        bath = {d: a ** sum(map(abs, d)) for d in product((-1, 0, 1), repeat=q)}
        for c in ("0.5", "1", "2"):
            l = a * mpf(c)
            scale = a ** 2 * l ** (2 * q - 2)                     # size of the v = 1 term
            got = float(K.exact_J(q, inner, bath, l) / scale)
            want = sum((1 / float(c)) ** (2 * i) * z for i, z in enumerate(parts))
            print(f"q={q} seed={seed} lambda/alpha={c}: exact {got:.7g}  formula {want:.7g}  "
                  f"Z=[{', '.join(f'{z:.4g}' for z in parts)}]", flush=True)
