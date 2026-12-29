"""Two checks on the weights W(M).

(1) For series-parallel graphs, three numbers per two-terminal piece give W.  Even piece: values (A, B, C) of the
    root kernel on equal, overlapping, disjoint roots; odd piece: (A, B).  All at x = 1.
(2) Contraction inequality W(M/e) <= W(M) <= 2 W(M/e), tested for every edge of random even multigraphs.
    Contracting an edge of a multiple bond leaves loops, and each loop is a factor <r, r> = 2.

usage: python weights_contract.py
"""
import random
from itertools import combinations

import numpy as np

from weights_large import W, complete, bipartite, random_even, OCTAHEDRON


def weight(edges):
    loops = sum(u == v for u, v in edges)
    rest = [e for e in edges if e[0] != e[1]]
    if not rest:
        return 2 ** loops / 2
    return 2 ** loops * W(rest)


def contract(edges, i):
    u, v = edges[i]
    return [tuple(sorted((u if a == v else a, u if b == v else b))) for j, (a, b) in enumerate(edges) if j != i]


# ---- series-parallel pieces: ("odd" | "even", values, edge list, terminals) ----

def series(g, h):
    parity, p, q = g[0], g[1], h[1]
    if parity == "odd":
        l1 = (p[0] - p[1]) * (q[0] - q[1])
        l2 = (p[0] - 2 * p[1]) * (q[0] - 2 * q[1])
        return "odd", (2 * l1 - l2, l1 - l2)
    A, B, C = p
    a, b, c = q
    return "even", (A * a - 2 * B * b + C * c,
                    A * b + B * a - B * b - 2 * (B * c + C * b) + 3 * C * c,
                    A * c + C * a + 4 * B * b - 6 * (B * c + C * b) + 6 * C * c)


def parallel(g, h):
    parity = "even" if g[0] == h[0] else "odd"
    p, q = g[1], h[1]
    if parity == "odd":
        return "odd", (p[0] * q[0], p[1] * q[1])
    values = [x * y for x, y in zip(p, q)]
    return "even", tuple(values) if len(values) == 3 else (values[0], values[1], 0)


def build(rng, size, counter):
    """random two-terminal series-parallel graph on terminals 0, 1 with the given number of edges"""
    if size == 1:
        return "odd", (2, 1), [(0, 1)]
    k = rng.randint(1, size - 1)
    for _ in range(50):
        g, h = build(rng, k, counter), build(rng, size - k, counter)
        in_series = rng.random() < 0.5
        if not in_series or g[0] == h[0]:
            break
    else:
        in_series = False

    def relabel(edges, names):
        fresh = {}
        out = []
        for e in edges:
            new = []
            for w in e:
                if w in names:
                    new.append(names[w])
                else:
                    if w not in fresh:
                        counter[0] += 1
                        fresh[w] = counter[0]
                    new.append(fresh[w])
            out.append(tuple(new))
        return out

    if in_series:
        counter[0] += 1
        middle = counter[0]
        edges = relabel(g[2], {0: 0, 1: middle}) + relabel(h[2], {0: middle, 1: 1})
        return (*series(g, h), edges)
    edges = relabel(g[2], {0: 0, 1: 1}) + relabel(h[2], {0: 0, 1: 1})
    return (*parallel(g, h), edges)


def check_series_parallel(trials=400):
    rng = random.Random(5)
    done = bad = outside = 0
    while done < trials:
        parity, values, edges = build(rng, rng.randint(2, 11), [1])
        if parity != "even" or len({w for e in edges for w in e}) > 9:
            continue
        done += 1
        A, B, C = values
        bad += (A - 2 * B + C) / 2 != weight(edges)
        outside += not (C >= 0 and B - C > 0 and A - 3 * B + 2 * C >= 0)
    print(f"series-parallel: {trials} even graphs, formula mismatches {bad}, outside the cone {outside}", flush=True)


def check_contraction(graphs, label):
    low = high = count = 0
    examples = []
    for g in graphs:
        w = weight(g)
        for i in {e: i for i, e in enumerate(g)}.values():
            c = weight(contract(g, i))
            count += 1
            if w < c:
                low += 1
                examples.append((g, g[i], w, c))
            if w > 2 * c:
                high += 1
                examples.append((g, g[i], w, c))
    print(f"contraction, {label}: {len(graphs)} graphs, {count} edges, W < W(M/e): {low}, W > 2 W(M/e): {high}",
          flush=True)
    for e in examples[:2]:
        print("   ", e)


def check_identities(xs=range(3, 10)):
    """the products of the four matrices on pairs of colours used in the proof, in exact integers"""
    failures = 0
    for x in xs:
        P = list(combinations(range(x), 2))
        n = len(P)
        roots = np.array([[(c == a) - (c == b) for c in range(x)] for a, b in P])
        I, J = np.eye(n, dtype=int), np.ones((n, n), dtype=int)
        G = roots @ roots.T
        K = np.array([[len(set(p) & set(q)) for q in P] for p in P]) + I
        products = [(G @ G, x * G), (K @ K, x * K + (1 - x) * I + 4 * J), (K @ J, (2 * x - 1) * J), (J @ J, n * J),
                    (I * K, 3 * I), (K * K, K + 6 * I), (K * J, K), (G * G, K + I), (G * I, 2 * I),
                    (G * K, G + 4 * I), (G * J, G)]
        failures += sum(not np.array_equal(a, b) for a, b in products)
    print(f"matrix identities for x = {xs.start}..{xs.stop - 1}: {failures} failures", flush=True)


if __name__ == "__main__":
    check_identities()
    check_series_parallel()
    check_contraction([complete(5), complete(7), bipartite(4, 4), OCTAHEDRON,
                       [(i, (i + d) % 9) for i in range(9) for d in (1, 2)]], "named graphs")
    rng = random.Random(11)
    for nv, cycles, trials in ((4, 3, 300), (5, 4, 300), (6, 3, 300), (6, 5, 100), (7, 3, 200)):
        check_contraction([random_even(rng, nv, cycles) for _ in range(trials)], f"{nv} vertices, {cycles} cycles")
