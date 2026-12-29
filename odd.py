"""Odd numbers of qubits, 1/2 < tau < 1:  J_T / (alpha^(2m) lambda^(2m+2)) -> R_T,  |T| = 2m + 1,

R_T = sum over (qubit c, Hamiltonian cycle C of the others) of prod_C G * sum_{v in C} G_cv^2
      + 2 * sum over spanning figure-eights (two cycles of even length >= 4 sharing one qubit) of prod G.

Checked exactly with a correlation-free bath (factor alpha per flipped qubit) for 5 and 7 qubits.
usage: python odd.py [q] [seed]
"""
import sys
from itertools import combinations, permutations, product

import numpy as np
from mpmath import mp, mpf

import kparty as K

mp.dps = 90


def cycles(vertices):
    """each cycle through all of `vertices` once, as a closed walk"""
    first, rest = vertices[0], vertices[1:]
    for order in permutations(rest):
        if len(order) < 2 or order[0] < order[-1]:
            yield (first,) + order + (first,)


def weight(G, walk):
    return np.prod([G[a][b] for a, b in zip(walk, walk[1:])])


def one_missed(G):
    q = len(G)
    total = 0.0
    for c in range(q):
        rest = [v for v in range(q) if v != c]
        for walk in cycles(rest):
            total += weight(G, walk) * sum(G[c][v] ** 2 for v in rest)
    return total


def figure_eights(G):
    q = len(G)
    total = 0.0
    for u in range(q):
        rest = [v for v in range(q) if v != u]
        for size in range(3, len(rest) - 2, 2):            # one loop has size + 1 vertices
            for part in combinations(rest, size):
                other = [v for v in rest if v not in part]
                if (len(other), other) < (len(part), list(part)):
                    continue                               # loops are unordered
                left = sum(weight(G, w) for w in cycles([u] + list(part)))
                right = sum(weight(G, w) for w in cycles([u] + other))
                total += left * right
    return total


def closed_by_the_rest(G, p):
    """sum over pairs a<b of p[a][b] times the sum over Hamiltonian paths from a to b of prod G"""
    total = 0.0
    for order in permutations(range(len(G))):
        if order[0] < order[-1]:
            total += p[order[0]][order[-1]] * weight(G, order)
    return total


def even_part(G):
    """R_T: figure-eights for five qubits and more, e_T / 2 for three"""
    q = len(G)
    if q == 3:
        return 0.5 * sum(np.prod([G[v][w] ** 2 for w in range(q) if w != v]) for v in range(q))
    return one_missed(G) + 2 * figure_eights(G)


def window(q, seed):
    """correlated bath: factor exp(-sum d_a d_b p_ab) on top of alpha per flipped qubit.
    J_T / (alpha^2m lambda^(2m+2)) -> R_T - (alpha/lambda)^2 sum p_ab paths_ab ;  p = (lambda/alpha)^2 g"""
    rng = np.random.default_rng(seed)
    G, _ = K.draw(rng, q, q + 1)
    g = rng.standard_normal((q, q))
    g = np.triu(g, 1) + np.triu(g, 1).T
    inner = [[mpf(float(v)) for v in row] for row in G]
    m = (q - 1) // 2
    a = mpf("0.001")
    even, odd = even_part(G), closed_by_the_rest(G, g)
    for s, l in ((mpf(1), mpf("1e-5")), (mpf(30), mpf("1e-7"))):   # weight of the path term, gate angle
        p = [[s * (l / a) ** 2 * mpf(float(v)) for v in row] for row in g]
        bath = {}
        for d in product((-1, 0, 1), repeat=q):
            corr = sum(d[i] * d[j] * p[i][j] for i in range(q) for j in range(i + 1, q))
            bath[d] = a ** sum(map(abs, d)) * mp.exp(-corr)
        got = float(K.exact_J(q, inner, bath, l) / (a ** (2 * m) * l ** (2 * m + 2)))
        print(f"q={q} seed={seed} weight={int(s)}: exact {got:.7g}   R - weight*paths = {even - int(s) * odd:.7g}"
              f"   (R {even:.5g}, paths {odd:.5g})", flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "window":
        for q in map(int, sys.argv[2].split(",")):
            for seed in map(int, sys.argv[3].split(",")):
                window(q, seed)
        sys.exit()
    q = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    G, _ = K.draw(np.random.default_rng(seed), q, q + 1)
    inner = [[mpf(float(v)) for v in row] for row in G]
    m = (q - 1) // 2
    missed, eights = one_missed(G), figure_eights(G)
    for alpha, lam in (("0.001", "0.00001"),):
        a, l = mpf(alpha), mpf(lam)
        bath = {d: a ** sum(map(abs, d)) for d in product((-1, 0, 1), repeat=q)}
        got = float(K.exact_J(q, inner, bath, l) / (a ** (2 * m) * l ** (2 * m + 2)))
        print(f"q={q} seed={seed}: exact {got:.7g}   one-missed {missed:.7g}   figure-eights {eights:.7g}"
              f"   R = one-missed + 2 eights = {missed + 2 * eights:.7g}", flush=True)
