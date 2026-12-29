"""Weights of the star graph for one 14-qubit state, and its minimal cuts against the entropies."""
import sys
sys.path.insert(0, ".")
from itertools import combinations
import numpy as np
import figures2 as f
n = f.NTOP
q = f.Quench(n)
G = f.symmetric(np.random.default_rng(912), n)
S = f.entropies(q, q.state(G, 2.0), 4, 1)
J = f.interactions(S, 4)
a, b, e = f.graph_weights(S, J, 4)
print("n", n, "purifier edges", [round(float(x), 5) for x in e])
for T in sorted(a, key=lambda T: (len(T), sorted(T))):
    print(sorted(T), "J %.5f alpha %.5f beta %.5f" % (J[T], a[T], b.get(T, 0.0)))
worst = 0.0
for X in f.subsets(4):
    cut = sum(e[i] for i in X)
    for T, w in a.items():
        k, K = len(X & T), len(T)
        cut += w * min(k, K - k + K - 1) + b.get(T, 0.0) * min(k, K - k + K - 3)
    worst = max(worst, abs(cut - S[X]))
print("max |min cut - entropy|", worst, "S_i", [round(float(S[frozenset([i])]), 4) for i in range(4)])
