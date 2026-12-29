"""J_T = (-1)^k I_k of k single qubits after the random Ising quench, exactly, against the two-term formula

    J_T / (alpha^2 lambda^(2k-2)) = e/2 + rho Q_k,      alpha^2 = n^-tau,  rho = alpha^2 / lambda^2.

usage: python kparty.py [n] [draws]
The bath (n - k qubits) enters through one product per flip pattern, computed once in double precision
and reused for every region, so only the factors inside T need high precision.
"""
import sys
from itertools import combinations, product

import numpy as np
from mpmath import mp, mpf

mp.dps = 60


def bath_factors(G_bath, lam):
    """pattern in {-1,0,1}^k (up to sign) -> prod over bath qubits of cos(lam sum_i G_ij d_i)"""
    k = G_bath.shape[0]
    out = {}
    for d in product((-1, 0, 1), repeat=k):
        if d in out:
            continue
        x = lam * (np.asarray(d, float) @ G_bath)
        value = mpf(float(np.exp(np.sum(np.log(np.cos(x))))))
        out[d] = out[tuple(-v for v in d)] = value
    return out


def entropy(region, k, inner, bath, lam):
    """von Neumann entropy (nats) of the qubits in region"""
    m = len(region)
    others = [c for c in range(k) if c not in region]
    cache = {}

    def element(d):
        if d not in cache:
            full = [0] * k
            for i, v in zip(region, d):
                full[i] = v
            value = bath[tuple(full)]
            for c in others:
                value *= mp.cos(lam * sum(inner[i][c] * v for i, v in zip(region, d)))
            cache[d] = cache[tuple(-v for v in d)] = value
        return cache[d]

    states = list(product((1, -1), repeat=m))
    rho = mp.matrix(len(states))
    for a, z in enumerate(states):
        for b, w in enumerate(states):
            rho[a, b] = element(tuple((p - q) // 2 for p, q in zip(z, w))) / len(states)
    return -mp.fsum(v * mp.log(v) for v in mp.eigsy(rho, eigvals_only=True))


def exact_J(k, inner, bath, lam):
    total = mpf(0)
    for size in range(1, k + 1):
        for region in combinations(range(k), size):
            total -= (-1) ** (k - size) * entropy(region, k, inner, bath, lam)
    return total


def e_term(G):
    k = len(G)
    return sum(np.prod([G[v][w] ** 2 for w in range(k) if w != v]) for v in range(k))


def Q(G):
    """sum over pairs {a,b} of Phi_ab; for k = 4 it is twice the sum of the three 4-cycle products"""
    k = len(G)
    total = 0.0
    for a, b in combinations(range(k), 2):
        rest = [c for c in range(k) if c not in (a, b)]
        x = np.array([G[a][c] for c in rest])
        y = np.array([G[b][c] for c in rest])
        u, p = x * x + y * y, x * y
        total += (np.prod(u + 2 * p) + np.prod(u - 2 * p) - 2 * np.prod(u + p) - 2 * np.prod(u - p)
                  + 2 * np.prod(u)) / 4
    return total


def draw(rng, k, n):
    G = rng.standard_normal((k, k))
    G = np.triu(G, 1) + np.triu(G, 1).T
    return G, rng.standard_normal((k, n - k))


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 10 ** 6
    draws = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    rng = np.random.default_rng(5)
    for k in (4, 5):
        for tau in (0.7, 1.0, 1.5):
            lam = float(np.sqrt(tau * np.log(n) / n))
            alpha2 = n ** -tau
            for _ in range(draws):
                G, G_bath = draw(rng, k, n)
                inner = [[mpf(float(v)) for v in row] for row in G]
                J = exact_J(k, inner, bath_factors(G_bath, lam), mpf(lam))
                got = float(J) / (alpha2 * lam ** (2 * k - 2))
                direct, indirect = e_term(G) / 2, alpha2 / lam ** 2 * Q(G)
                print(f"k={k} tau={tau} n={n}: exact {got:12.5g}   formula {direct + indirect:12.5g}"
                      f"   (direct {direct:.4g}, indirect {indirect:.4g})", flush=True)
