"""Exact -I3 of three qubits after the random Ising quench, for large n.

The reduced state of the qubits in a region A is sigma_A = E_y prod_{i in A} rho(h_i), so each
Pauli correlator is an average of products of n - |A| cosines.  -I3 is obtained from the deficits
log 2^|A| - S(sigma) with sigma = (1 + M) / 2^|A|, computed from the eigenvalues of M with log1p,
which keeps the accuracy that the entropies themselves would lose.

Prediction: with tau = 1/2 + s / log n,
    -I3 / (lambda^4 n^-tau) -> (x^2 y^2 + x^2 z^2 + y^2 z^2) / 2 - e^-s (g1 y z + g2 x z + g3 x y)
with x, y, z, g1, g2, g3 independent standard Gaussians.
"""
from itertools import combinations, product
from math import erfc, log, sqrt

import numpy as np

X = np.array([[0, 1], [1, 0]], complex)
Y = np.array([[0, -1j], [1j, 0]])
I = np.eye(2)


def paulis(size):
    """all strings over {I, X, Y} with an even number of Y, except the identity"""
    out = []
    for word in product("IXY", repeat=size):
        if word.count("Y") % 2 or set(word) == {"I"}:
            continue
        m = np.eye(1)
        for c in word:
            m = np.kron(m, {"I": I, "X": X, "Y": Y}[c])
        out.append((word, m))
    return out


STRINGS = {k: paulis(k) for k in (1, 2, 3)}


def correlator(word, sites, G, lam, outside):
    """E prod_{X} cos(lam h_i) prod_{Y} sin(lam h_i), h_i = sum_{j outside} G_ij y_j"""
    used = [(s, c) for s, c in zip(sites, word) if c != "I"]
    total = 0
    for eps in product((1, -1), repeat=len(used)):
        field = sum(e * G[s] for e, (s, _) in zip(eps, used))
        value = np.prod(np.cos(lam * field[outside]))
        coefficient = 1
        for e, (_, c) in zip(eps, used):
            if c == "Y":
                coefficient *= e / 1j
        total += coefficient * value
    return (total / 2 ** len(used)).real


def deficit(sites, G, lam):
    """|A| log 2 - S(sigma_A) = tr f(M) / 2^|A| with f(w) = (1 + w) log(1 + w) - w, as tr M = 0.
    (A power series in M can diverge: the norm of M is about (1 + a)^|A| - 1.)"""
    outside = np.ones(G.shape[1], bool)
    outside[list(sites)] = False
    M = sum(correlator(word, sites, G, lam, outside) * m for word, m in STRINGS[len(sites)])
    w = np.linalg.eigvalsh(M)
    return float(np.sum((1 + w) * np.log1p(w) - w) / len(w))


def minus_I3(G, lam):
    """G has three rows (the qubits 0, 1, 2) and n columns"""
    d = {c: deficit(c, G, lam) for k in (1, 2, 3) for c in combinations(range(3), k)}
    # -I3 = S_AB + S_AC + S_BC - S_A - S_B - S_C - S_ABC with S = |A| log 2 - deficit
    return (d[(0,)] + d[(1,)] + d[(2,)] + d[(0, 1, 2)]
            - d[(0, 1)] - d[(0, 2)] - d[(1, 2)])


def draw(rng, n):
    G = rng.standard_normal((3, n))
    for i in range(3):
        G[i, i] = 0.0
        for j in range(i):
            G[i, j] = G[j, i]
    return G


def limit_value(x, y, z, g, s):
    return ((x * y) ** 2 + (x * z) ** 2 + (y * z) ** 2) / 2 - np.exp(-s) * (
        g[0] * y * z + g[1] * x * z + g[2] * x * y)


def limit_probability(s, samples=2_000_000, seed=1):
    """P(-I3 < 0) in the limit: E Phi(-e^s sqrt(e2) / 2)"""
    rng = np.random.default_rng(seed)
    x, y, z = rng.standard_normal((3, samples))
    e2 = (x * y) ** 2 + (x * z) ** 2 + (y * z) ** 2
    arg = np.exp(s) * np.sqrt(e2) / 2 / sqrt(2)
    return float(np.mean([erfc(v) / 2 for v in arg[:200000]]))


if __name__ == "__main__":
    rng = np.random.default_rng(2)
    print("one draw at a time: exact -I3 / (lambda^4 n^-tau) against the leading formula")
    for n in (10 ** 3, 10 ** 4, 10 ** 5, 10 ** 6):
        for tau in (0.35, 0.5, 0.8):
            G = draw(rng, n)
            lam = sqrt(tau * log(n) / n)
            exact = minus_I3(G, lam) / (lam ** 4 * n ** -tau)
            x, y, z = G[0, 1], G[0, 2], G[1, 2]
            rest = np.ones(n, bool)
            rest[:3] = False
            g = [G[0, rest] @ G[1, rest] / sqrt(n), G[0, rest] @ G[2, rest] / sqrt(n),
                 G[1, rest] @ G[2, rest] / sqrt(n)]
            predicted = limit_value(x, y, z, g, (tau - 0.5) * log(n))
            print(f"  n={n:>8} tau={tau}: exact {exact:10.4f}   formula {predicted:10.4f}")
    print("share of draws with -I3 < 0 in the window tau = 1/2 + s / log n")
    for s in (-1.5, 0.0, 1.0):
        line = f"  s={s:+.1f}: limit {limit_probability(s):.3f};"
        for n, draws in ((10 ** 3, 3000), (10 ** 4, 1500)):
            tau = 0.5 + s / log(n)
            lam = sqrt(tau * log(n) / n)
            share = np.mean([minus_I3(draw(rng, n), lam) < 0 for _ in range(draws)])
            line += f"  n={n}: {share:.3f}"
        print(line, flush=True)
