"""For an even number q of qubits and 0 < tau < 1:  J_T / (alpha lambda)^q  ->  2 * H_T,
H_T the sum over the Hamiltonian cycles on T of the product of the couplings.  Exact check.

usage: python cycles.py [n] [draws] [tau ...]
"""
import sys
from itertools import permutations

import numpy as np
from mpmath import mpf

import kparty as K


def hamilton(G):
    k = len(G)
    total = 0.0
    for order in permutations(range(1, k)):
        if order[0] < order[-1]:                      # each cycle once
            walk = (0,) + order + (0,)
            total += np.prod([G[a][b] for a, b in zip(walk, walk[1:])])
    return total


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 10 ** 6
    draws = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    taus = [float(v) for v in sys.argv[3:]] or [0.3, 0.5, 0.7]
    for q in (4, 6):
        rng = np.random.default_rng(8 + q)
        for _ in range(draws):
            G, G_bath = K.draw(rng, q, n)
            inner = [[mpf(float(v)) for v in row] for row in G]
            limit = 2 * hamilton(G)
            for tau in taus:
                lam = float(np.sqrt(tau * np.log(n) / n))
                J = K.exact_J(q, inner, K.bath_factors(G_bath, lam), mpf(lam))
                got = float(J) / (n ** (-tau * q / 2) * lam ** q)
                r = lam ** 2 / n ** -tau                       # 1 / rho
                full = limit + (r * K.Q(G) if q == 6 else 0) + r ** (q // 2 - 1) * K.e_term(G) / 2
                print(f"q={q} tau={tau} n={n}: exact {got:12.5g}   2 H_T = {limit:10.5g}"
                      f"   with pair and direct terms {full:12.5g}", flush=True)
