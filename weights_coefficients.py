"""theta_M(x) = Z_M(x) / binom(x, 2) as a polynomial in y = x - 1.

(1) theta from the sum over patterns of roots, for any connected graph (loops count a factor 2 each).
(2) The recursions for series-parallel pieces used in the proof, in the variables that stay non-negative:
    odd pieces (z1, z2), even pieces (m, l, b, c) = (y1 + y y2, y1 + y2, y2, y3).  Compared with (1).
(3) Tests on random even graphs that need not be series-parallel: coefficients of theta_M, and of
    theta_M - theta_(M/e).

usage: python weights_coefficients.py
"""
import random
from itertools import combinations

from weights_large import order_of, inner, complete, bipartite, random_even, OCTAHEDRON
from weights_contract import contract


# ---- polynomials in y as coefficient lists ----

def add(*ps):
    out = [0] * max(len(p) for p in ps)
    for p in ps:
        for i, a in enumerate(p):
            out[i] += a
    while len(out) > 1 and not out[-1]:
        out.pop()
    return out


def mul(*ps):
    out = [1]
    for p in ps:
        new = [0] * (len(out) + len(p) - 1)
        for i, a in enumerate(out):
            for j, b in enumerate(p):
                new[i + j] += a * b
        out = new
    return add(out)


def theta(edges):
    loops = sum(u == v for u, v in edges)
    edges = [e for e in edges if e[0] != e[1]]
    if not edges:
        return [2 ** loops]
    vs = sorted({u for e in edges for u in e})
    ix = {u: i for i, u in enumerate(vs)}
    n = len(vs)
    adj = [dict() for _ in range(n)]
    for u, v in edges:
        adj[ix[u]][ix[v]] = adj[ix[u]].get(ix[v], 0) + 1
        adj[ix[v]][ix[u]] = adj[ix[v]].get(ix[u], 0) + 1
    order = order_of(n, adj)
    back = [[(j, adj[order[i]][order[j]]) for j in range(i) if order[j] in adj[order[i]]] for i in range(n)]
    chosen = [(0, 1)] * n
    totals = {}

    def search(i, used, value):
        if i == n:
            totals[used] = totals.get(used, 0) + value
            return
        for r in list(combinations(range(used), 2)) + [(a, used) for a in range(used)] + [(used, used + 1)]:
            p = value
            for j, m in back[i]:
                q = inner(r, chosen[j])
                if not q:
                    break
                p *= q ** m
            else:
                chosen[i] = r
                search(i + 1, max(used, r[1] + 1), p)

    search(1, 2, 1)
    terms = []
    for k, t in totals.items():               # the first root is fixed: t (x-2)(x-3)...(x-k+1)
        terms.append(mul([t * 2 ** loops], *[[-j, 1] for j in range(1, k - 1)]))
    return add(*terms)


# ---- series-parallel pieces ----

Y1 = [1, 1]                                   # 1 + y = x
EDGE = ("odd", ([0], [1]))


def series(g, h):
    if g[0] == "odd":
        (a, b), (c, d) = g[1], h[1]
        return "odd", (mul(a, c), add(mul(a, d), mul(b, c), mul(Y1, b, d)))
    (m, l, b, c), (m2, l2, b2, c2) = g[1], h[1]
    half = mul([0, 1], Y1, c, c2)
    assert all(v % 2 == 0 for v in half)
    return "even", (mul(m, m2), mul(l, l2), add(mul(l, b2), mul(b, m2)),
                    add(mul(c2, add(l, mul([0, 2], b))), mul(c, add(l2, mul([0, 2], b2))), mul([4], b, b2),
                        [v // 2 for v in half]))


def parallel(g, h):
    if g[0] == "odd" and h[0] == "odd":
        (a, b), (c, d) = g[1], h[1]
        common = add(mul(a, c), mul([2], a, d), mul([2], b, c))
        return "even", (add(common, mul(Y1, b, d)), add(common, mul([2], b, d)), mul(b, d), [0])
    if g[0] == "even" and h[0] == "even":
        (m, l, b, c), (m2, l2, b2, c2) = g[1], h[1]
        common = add(mul(l, l2), mul([2], l, b2), mul([2], b, l2))
        return "even", (add(common, mul(Y1, b, b2), mul(m, c2), mul(c, m2)),
                        add(common, mul([2], b, b2), mul(l, c2), mul(c, l2)),
                        add(mul(b, b2), mul(b, c2), mul(c, b2)), mul(c, c2))
    if g[0] == "even":
        g, h = h, g
    (a, b), (_, l, b2, c2) = g[1], h[1]
    return "odd", (add(mul(a, add(l, mul([2], b2), c2)), mul([2], b, add(l, b2))), mul(b, add(b2, c2)))


def closed(piece):
    """theta of the piece closed by an edge (odd ends) or taken as it is (even ends)"""
    if piece[0] == "odd":
        z1, z2 = piece[1]
        return add(mul([2], z1), mul([2], Y1, z2))
    _, l, b, c = piece[1]
    # tr-sum of y1 I + y2 K + y3 J divided by binom(x, 2): y1 + (2x - 1) y2 + binom(x, 2) y3
    half = mul([0, 1], Y1, c)
    assert all(v % 2 == 0 for v in half)
    return add(l, mul([0, 2], b), [v // 2 for v in half])


def check_recursions(trials=300, seed=2):
    rng = random.Random(seed)
    pool = [(EDGE, [(0, 1)])]
    counter = [1]
    done = mismatches = negative = 0
    while done < trials:
        (g, eg), (h, eh) = rng.choice(pool), rng.choice(pool)
        in_series = rng.random() < 0.5 and g[0] == h[0]

        def copy(edges, ends):
            names = {0: ends[0], 1: ends[1]}
            out = []
            for e in edges:
                for v in e:
                    if v not in names:
                        counter[0] += 1
                        names[v] = counter[0]
                out.append((names[e[0]], names[e[1]]))
            return out

        if in_series:
            counter[0] += 1
            middle = counter[0]
            edges = copy(eg, (0, middle)) + copy(eh, (middle, 1))
            new = series(g, h)
        else:
            edges = copy(eg, (0, 1)) + copy(eh, (0, 1))
            new = parallel(g, h)
        graph = edges if new[0] == "even" else edges + [(0, 1)]
        if len({v for e in graph for v in e}) > 9 or len(edges) > 40:
            continue
        pool.append((new, edges))
        done += 1
        negative += any(v < 0 for p in new[1] for v in p)
        mismatches += closed(new) != theta(graph)
    print(f"recursions: {trials} series-parallel pieces, differ from the sum over roots: {mismatches}, "
          f"with a negative coefficient: {negative}", flush=True)


def check_general():
    named = [complete(5), complete(7), complete(9), bipartite(4, 4), bipartite(4, 6), OCTAHEDRON,
             [(i, (i + d) % 10) for i in range(10) for d in (1, 2)], bipartite(3, 3) * 2]
    pet = [(i, (i + 1) % 5) for i in range(5)] + [(5 + i, 5 + (i + 2) % 5) for i in range(5)] + [(i, i + 5) for i in range(5)]
    named += [pet * 2, pet + pet[10:]]
    bad = 0
    for g in named:
        p = theta(g)
        vertices = len({v for e in g for v in e})
        assert sum(p) == 2 ** len(g) and len(p) == vertices
        bad += min(p) < 0
    print(f"{len(named)} named graphs: negative coefficient in {bad}", flush=True)
    rng = random.Random(7)
    bad = count = 0
    for nv, cycles, trials in ((4, 3, 300), (5, 4, 300), (6, 3, 300), (6, 5, 100), (7, 3, 200), (8, 3, 100)):
        for _ in range(trials):
            p = theta(random_even(rng, nv, cycles))
            count += 1
            bad += min(p) < 0
    print(f"{count} random even graphs: negative coefficient in {bad}", flush=True)
    bad = total = 0
    for _ in range(250):
        g = random_even(rng, rng.choice((4, 5, 6)), rng.choice((2, 3, 4)))
        p = theta(g)
        for i in {e: i for i, e in enumerate(g)}.values():
            total += 1
            bad += min(add(p, mul([-1], theta(contract(g, i))))) < 0
    print(f"theta_M - theta_(M/e): {total} edges, with a negative coefficient: {bad}", flush=True)


if __name__ == "__main__":
    print("cycle of 5:", theta([(i, (i + 1) % 5) for i in range(5)]), " K5:", theta(complete(5)))
    check_recursions()
    check_general()
