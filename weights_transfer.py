"""theta_M(x) = Z_M(x) / binom(x, 2) by transfer: vertices are added one at a time and only the pattern of roots on the
boundary is kept.  The cost is linear in the number of vertices for graphs of bounded pathwidth.

A state is the tuple of roots (pairs of colour labels, numbered by first appearance) on the boundary vertices.  Its
value is the sum over all concrete colourings with that pattern, as a polynomial in xi = x - 1.  A new root may use
two old colours, one old and one of x - k others, or two others, where k colours are on the boundary.  Relabelling
may reverse the direction of a root, which changes the sign by (-1)^(edges already counted at that vertex).

usage: python weights_transfer.py
"""
import time

from weights_coefficients import theta, add, mul
from weights_contract import contract


def inner(r, s):
    (a, b), (c, d) = r, s
    return (a == c) - (a == d) - (b == c) + (b == d)


def transfer(edges, order=None):
    """coefficients of theta_M in xi, for a connected multigraph with even degrees and no loops"""
    adjacency = {}
    for u, v in edges:
        adjacency.setdefault(u, {})
        adjacency.setdefault(v, {})
        adjacency[u][v] = adjacency[u].get(v, 0) + 1
        adjacency[v][u] = adjacency[v].get(u, 0) + 1
    order = order or sorted(adjacency)
    position = {v: i for i, v in enumerate(order)}
    last = {v: max(position[u] for u in list(adjacency[v]) + [v]) for v in order}
    boundary = [order[0]]
    counted = {order[0]: 0}
    states = {((0, 1),): [1]}
    for step in range(1, len(order)):
        v = order[step]
        neighbours = [(i, adjacency[v][u]) for i, u in enumerate(boundary) if u in adjacency[v]]
        for i, m in neighbours:
            counted[boundary[i]] += m
        counted[v] = sum(m for _, m in neighbours)
        boundary.append(v)
        keep = [i for i, u in enumerate(boundary) if last[u] > step]
        odd = [counted[boundary[i]] % 2 for i in keep]
        new_states = {}
        for roots, value in states.items():
            k = 1 + max(max(r) for r in roots) if roots else 0
            choices = [((a, b), [2]) for b in range(k) for a in range(b)]
            choices += [((a, k), [2 * (1 - k), 2]) for a in range(k)]                     # x - k = xi + 1 - k
            choices += [((k, k + 1), mul([1 - k, 1], [-k, 1]))]                            # (x - k)(x - k - 1)
            for r, ways in choices:                       # every branch carries a factor 2, removed at the end
                weight = 1
                for i, m in neighbours:
                    p = inner(r, roots[i])
                    if not p:
                        break
                    weight *= p ** m
                else:
                    full = roots + (r,)
                    names, sign, out = {}, 1, []
                    for i, flip in zip(keep, odd):
                        a, b = full[i]
                        for c in (a, b):
                            if c not in names:
                                names[c] = len(names)
                        a, b = names[a], names[b]
                        if a > b:
                            a, b = b, a
                            if flip:
                                sign = -sign
                        out.append((a, b))
                    key = tuple(out)
                    term = mul([sign * weight], ways, value)
                    new_states[key] = add(new_states[key], term) if key in new_states else term
        states = {s: p for s, p in new_states.items() if any(p)}
        boundary = [boundary[i] for i in keep]
    total = add(*states.values())
    scale = 2 ** (len(order) - 1)
    assert all(c % scale == 0 for c in total)
    return [c // scale for c in total]


# ---- long graphs ----

def squared_cycle(n):
    return [(i, (i + d) % n) for i in range(n) for d in (1, 2)]


def doubled_rung_prism(n):
    """two n-cycles joined by doubled rungs: degrees 4"""
    edges = []
    for i in range(n):
        j = (i + 1) % n
        edges += [(2 * i, 2 * j), (2 * i + 1, 2 * j + 1), (2 * i, 2 * i + 1), (2 * i, 2 * i + 1)]
    return edges


def torus_grid(m, n):
    """C_m x C_n, degrees 4"""
    edges = []
    for i in range(n):
        for j in range(m):
            v = i * m + j
            edges += [(v, i * m + (j + 1) % m), (v, ((i + 1) % n) * m + j)]
    return edges


def chain_of_k5(n):
    """K5 blocks in a ring: block i shares one vertex with block i + 1 (degrees 4 and 8)"""
    edges = []
    for i in range(n):
        vs = [4 * i + t for t in range(4)] + [4 * ((i + 1) % n)]
        edges += [(a, b) for s, a in enumerate(vs) for b in vs[s + 1:]]
    return edges


def report(name, edges, contractions=1):
    start = time.time()
    p = transfer(edges)
    vertices = len({v for e in edges for v in e})
    low = []
    for i in range(0, len(edges), max(1, len(edges) // contractions))[:contractions]:
        g = contract(edges, i)
        loops = sum(a == b for a, b in g)
        q = transfer([e for e in g if e[0] != e[1]])
        low.append(min(add(p, mul([-(2 ** loops)], q))))
    print(f"{name}: {vertices} vertices, degree {len(p) - 1}, smallest coefficient {min(p)}, "
          f"sum is 2^E: {sum(p) == 2 ** len(edges)}, theta - theta/e smallest coefficient {min(low)}, "
          f"W^(1/V) = {(p[0] / 2) ** (1 / vertices) if p[0] < 10 ** 300 else 'large'} ({time.time() - start:.1f} s)",
          flush=True)


if __name__ == "__main__":
    for name, g in (("squared cycle 9", squared_cycle(9)), ("torus 3x3", torus_grid(3, 3)),
                    ("prism 5", doubled_rung_prism(5)), ("K5 ring 3", chain_of_k5(3))):
        print(f"check {name}: transfer equals sum over patterns: {transfer(g) == theta(g)}", flush=True)
    for n in (20, 60):
        report(f"squared cycle {n}", squared_cycle(n), 2)
    for n in (20, 60):
        report(f"doubled-rung prism {n}", doubled_rung_prism(n), 3)
    for n in (8, 20):
        report(f"torus 3x{n}", torus_grid(3, n), 2)
    report("K5 ring 10", chain_of_k5(10), 2)
