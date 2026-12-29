"""Checks for the theorem on small regions and the holographic entropy cone.

1. The two star graphs of the lemma: for k >= 4 the top coefficient of
   j -> min(j, k - j + w) has opposite signs at w = k - 2 and w = k - 4.
2. Exact states of the random commuting Ising quench: -I3 of three small regions
   against the first-order formula sum q_J m_J h(a_J).
"""
from itertools import combinations
from math import comb, log

import numpy as np


def top_coefficient(k, w):
    return sum((-1) ** (k - j) * comb(k, j) * min(j, k - j + w) for j in range(k + 1))


def one_qubit_entropy(a):
    p = (1 + a) / 2
    return 0.0 if p >= 1 else -(p * log(p) + (1 - p) * log(1 - p))


def state(n, lam, rng):
    x = 1 - 2 * ((np.arange(1 << n)[:, None] >> np.arange(n)) & 1).astype(np.float32)
    G = np.triu(rng.standard_normal((n, n)), 1).astype(np.float32)
    phase = np.einsum("bi,bi->b", x @ G, x)
    return np.exp(-0.5j * lam * phase.astype(np.float64)) / 2 ** (n / 2)


def entropy(psi, n, sites):
    rest = [i for i in range(n) if i not in sites]
    t = psi.reshape((2,) * n).transpose([n - 1 - i for i in list(sites) + rest])
    s = np.linalg.svd(t.reshape(1 << len(sites), -1), compute_uv=False) ** 2
    s = s[s > 1e-15]
    return float(-(s * np.log(s)).sum())


if __name__ == "__main__":
    for k in range(4, 11):
        print(f"k={k} w=k-2: {top_coefficient(k, k - 2)}  w=k-4: {top_coefficient(k, k - 4)}")
    print("triple, w=1:", top_coefficient(3, 1), " pair, w=0:", top_coefficient(2, 0))
    rng = np.random.default_rng(1225)
    for n, size in ((14, 1), (14, 2), (18, 2)):
        for tau in (1.0, 1.5, 2.0):
            lam = (tau * log(n) / n) ** 0.5
            regions = [tuple(range(i * size, (i + 1) * size)) for i in range(3)]
            terms = [(+1, c) for c in combinations(range(3), 2)]
            terms += [(-1, c) for c in combinations(range(3), 1)] + [(-1, (0, 1, 2))]
            exact, formula = [], 0.0
            for q, J in terms:
                m = size * len(J)
                formula += q * m * one_qubit_entropy(np.exp(-lam ** 2 * (n - m) / 2))
            for _ in range(40):
                psi = state(n, lam, rng)
                exact.append(sum(q * entropy(psi, n, [s for i in J for s in regions[i]])
                                 for q, J in terms))
            e = np.array(exact)
            print(f"n={n} size={size} tau={tau}: -I3 mean {e.mean():.5f} "
                  f"(se {e.std() / len(e) ** 0.5:.5f}), share positive {(e > 0).mean():.2f}, "
                  f"product-state formula {formula:.5f}", flush=True)
