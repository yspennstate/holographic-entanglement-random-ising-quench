"""Exact four-party information of four qubits after the quench against its two leading terms.

J4 = I4 = sum over subsets X of (-1)^(4-|X|) deficit(X).  Prediction for tau > 1/2:
    I4 = alpha^2 lambda^6 e3 / 2 + 2 alpha^4 lambda^4 Q4 + smaller,   alpha^2 = n^-tau,
    e3 = sum over qubits b of the product of G_bd^2 over the three other qubits d,
    Q4 = sum over the three 4-cycles on the four qubits of the product of their couplings.
The first term has the sign of the star graph.  The second comes from pairs that are correlated
through the other two qubits.  They cross where alpha^2 = lambda^2, that is at tau = 1.
"""
from itertools import combinations
from math import log, sqrt

import numpy as np

import transition as T

T.STRINGS[4] = T.paulis(4)


def entropy_term(w):
    """(1 + w) log(1 + w) - w, by its series where the difference would cancel"""
    series = sum((-w) ** k / (k * (k - 1)) for k in range(2, 14))
    with np.errstate(divide="ignore", invalid="ignore"):
        direct = (1 + w) * np.log1p(w) - w
    return np.where(np.abs(w) < 0.1, series, direct)


def deficit(sites, G, lam):
    outside = np.ones(G.shape[1], bool)
    outside[list(sites)] = False
    M = sum(T.correlator(word, sites, G, lam, outside) * m for word, m in T.STRINGS[len(sites)])
    return float(np.sum(entropy_term(np.linalg.eigvalsh(M))) / 2 ** len(sites))


def information4(G, lam):
    return sum((-1) ** (4 - k) * deficit(c, G, lam)
               for k in (1, 2, 3, 4) for c in combinations(range(4), k))


def cycles(G):
    a, b, c, d = 0, 1, 2, 3
    return sum(G[p, q] * G[q, r] * G[r, s] * G[s, p]
               for p, q, r, s in ((a, c, b, d), (a, b, c, d), (a, b, d, c)))


def star_invariant(G):
    return sum(np.prod([G[b, d] ** 2 for d in range(4) if d != b]) for b in range(4))


def draw(rng, n):
    G = rng.standard_normal((4, n))
    for i in range(4):
        G[i, i] = 0.0
        for j in range(i):
            G[i, j] = G[j, i]
    return G


if __name__ == "__main__":
    rng = np.random.default_rng(6)
    print("exact I4 / (alpha^4 lambda^4) against (lambda/alpha)^2 e3 / 2 + 2 Q4")
    for n in (300, 1000, 3000, 10000):
        for tau in (0.7, 1.0, 1.3):
            G = draw(rng, n)
            lam = sqrt(tau * log(n) / n)
            unit = n ** (-2 * tau) * lam ** 4
            formula = lam ** 2 * n ** tau * star_invariant(G) / 2 + 2 * cycles(G)
            print(f"  n={n:>6} tau={tau}: exact {information4(G, lam) / unit:10.4f}   formula {formula:10.4f}",
                  flush=True)
    q = np.random.default_rng(1).standard_normal((4, 4, 1_000_000))
    q4 = (q[0, 2] * q[1, 2] * q[1, 3] * q[0, 3] + q[0, 1] * q[1, 2] * q[2, 3] * q[0, 3]
          + q[0, 1] * q[1, 3] * q[2, 3] * q[0, 2])
    print(f"limit of P(I4 < 0) for 1/2 < tau < 1: {np.mean(q4 < 0):.4f}")
