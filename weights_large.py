"""W(M) for larger even multigraphs, from the root formula summed over colour patterns.

Each vertex gets a root {a, b}; adjacent roots must share a colour or the product vanishes, so a search in a
connected vertex order visits very few patterns.  A pattern with k colours stands for x(x-1)...(x-k+1)/2
assignments, whose derivative at x = 1 is (-1)^k (k-2)! / 2.

usage: python weights_large.py
"""
import random
from functools import lru_cache
from itertools import combinations
from math import factorial


def order_of(n, adjacency):
    order, seen = [0], {0}
    while len(order) < n:
        best = max((v for v in range(n) if v not in seen),
                   key=lambda v: (sum(adjacency[v].get(u, 0) for u in seen), -v))
        order.append(best)
        seen.add(best)
    return order


def inner(r, s):
    (a, b), (c, d) = r, s
    return (a == c) - (a == d) - (b == c) + (b == d)


def W(edges):
    vertices = sorted({u for e in edges for u in e})
    index = {u: i for i, u in enumerate(vertices)}
    n = len(vertices)
    adjacency = [dict() for _ in range(n)]
    for u, v in edges:
        adjacency[index[u]][index[v]] = adjacency[index[u]].get(index[v], 0) + 1
        adjacency[index[v]][index[u]] = adjacency[index[v]].get(index[u], 0) + 1
    order = order_of(n, adjacency)
    back = [[(j, adjacency[order[i]][order[j]]) for j in range(i) if order[j] in adjacency[order[i]]]
            for i in range(n)]
    assert all(back[i] for i in range(1, n)), "graph must be connected"
    chosen = [(0, 1)] * n
    totals = {}

    def search(i, used, value):
        if i == n:
            totals[used] = totals.get(used, 0) + value
            return
        for r in roots(used):
            product = value
            for j, m in back[i]:
                p = inner(r, chosen[j])
                if not p:
                    break
                product *= p ** m
            else:
                chosen[i] = r
                search(i + 1, used + (r[1] >= used) + (r[0] >= used), product)

    @lru_cache(maxsize=None)
    def roots(used):
        return list(combinations(range(used), 2)) + [(a, used) for a in range(used)]

    search(1, 2, 1)
    twice = sum(t * (-1) ** k * factorial(k - 2) for k, t in totals.items())
    assert twice % 2 == 0
    return twice // 2


def complete(n):
    return list(combinations(range(n), 2))


def bipartite(a, b):
    return [(i, a + j) for i in range(a) for j in range(b)]


OCTAHEDRON = [e for e in complete(6) if e not in ((0, 1), (2, 3), (4, 5))]


def random_even(rng, nv, cycles):
    while True:
        edges = []
        for _ in range(cycles):
            walk = rng.sample(range(nv), rng.randint(3, nv))
            edges += [tuple(sorted((walk[i - 1], walk[i]))) for i in range(len(walk))]
        seen = {edges[0][0]}
        for _ in range(nv):
            seen |= {b for e in edges if set(e) & seen for b in e}
        if seen == {u for e in edges for u in e}:
            return edges


if __name__ == "__main__":
    print("check: K5", W(complete(5)), "(236)   8 parallel", W([(0, 1)] * 8), "(127)")
    for name, g in (("octahedron", OCTAHEDRON), ("K_{4,4}", bipartite(4, 4)), ("K7", complete(7)),
                    ("K_{2,6}", bipartite(2, 6)), ("K_{4,6}", bipartite(4, 6)), ("K9", complete(9))):
        if name in ("K9", "K_{4,6}") :
            continue
        print(f"{name}: W = {W(g)}", flush=True)
    rng = random.Random(3)
    lowest, count = None, 0
    for nv, cycles, trials in ((6, 3, 300), (6, 5, 200), (7, 3, 200), (8, 3, 100)):
        values = []
        for _ in range(trials):
            g = random_even(rng, nv, cycles)
            values.append((W(g), len(g), tuple(sorted(g))))
        count += trials
        small = min(values)
        print(f"{trials} random even graphs, {nv} vertices, {cycles} cycles: smallest W = {small[0]} "
              f"({small[1]} edges), non-positive: {sum(v[0] <= 0 for v in values)}", flush=True)
        if small[0] <= 0:
            print("   counterexample:", small[2])
