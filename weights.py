"""The graph weights of the general formula, W(M) = (-1)^|E| chi_M'(1) (the weight w(M) is W(M) divided by
the factorials of the edge multiplicities), computed exactly by enumerating colour classes.

usage: python weights.py
"""
from math import factorial


def set_partitions(n):
    def grow(prefix, used):
        if len(prefix) == n:
            yield prefix, used
            return
        for b in range(used + 1):
            yield from grow(prefix + (b,), used + (b == used))
    yield from grow((), 0)


def W(edges):
    """sum over colourings in which every vertex sees exactly two colours, derivative at x = 1, with the
    sign (-1)^ceil(i/2) (-1)^ceil(j/2) at each vertex and the overall (-1)^|E|"""
    vertices = sorted({u for e in edges for u in e})
    at = [[k for k, e in enumerate(edges) if u in e] for u in vertices]
    total = 0
    for colour, k in set_partitions(len(edges)):
        if k < 2:
            continue
        sign = 1
        for inc in at:
            split = {}
            for e in inc:
                split[colour[e]] = split.get(colour[e], 0) + 1
            if len(split) != 2:
                break
            i, j = split.values()
            if ((i + 1) // 2 + (j + 1) // 2) % 2:
                sign = -sign
        else:
            total += sign * (-1) ** k * factorial(k - 2)
    return (-1) ** len(edges) * total


def cycle(n, start=0):
    return [(start + i, start + (i + 1) % n) for i in range(n)]


def glue(a, b):
    """identify the first vertex of b with the first vertex of a"""
    top = max(u for e in a for u in e) + 1
    ren = lambda u: a[0][0] if u == b[0][0] else u + top
    return a + [(ren(u), ren(v)) for u, v in b]


def subdivide(edges, k):
    new = max(u for e in edges for u in e) + 1
    u, v = edges[k]
    return edges[:k] + [(u, new), (new, v)] + edges[k + 1:]


bundle4 = [(0, 1)] * 4
bundle6 = [(0, 1)] * 6
doubled_triangle = [(0, 1), (0, 1), (1, 2), (1, 2), (0, 2), (0, 2)]
K5 = [(i, j) for i in range(5) for j in range(i + 1, 5)]

GRAPHS = {
    "cycle 2": [(0, 1)] * 2, "cycle 3": cycle(3), "cycle 6": cycle(6),
    "4 parallel": bundle4, "6 parallel": bundle6, "8 parallel": [(0, 1)] * 8,
    "doubled triangle": doubled_triangle,
    "doubled path": [(0, 1), (0, 1), (1, 2), (1, 2)],
    "K5": K5,
}

if __name__ == "__main__":
    values = {name: W(g) for name, g in GRAPHS.items()}
    for name, v in values.items():
        print(f"{name:18s} W = {v}")
    print("\nglued at a vertex: W(glued) against W(a) W(b)")
    pairs = [("cycle 3", "cycle 3"), ("cycle 2", "cycle 3"), ("4 parallel", "cycle 3"),
             ("4 parallel", "4 parallel"), ("doubled triangle", "cycle 3"), ("K5", "cycle 2")]
    for a, b in pairs:
        got = W(glue(GRAPHS[a], GRAPHS[b]))
        print(f"  {a} + {b}: {got}  against {values[a] * values[b]}")
    print("\none edge subdivided: W(subdivided) against W")
    for name in ("cycle 3", "4 parallel", "6 parallel", "doubled triangle", "K5"):
        print(f"  {name}: {W(subdivide(GRAPHS[name], 0))}  against {values[name]}")
    twice = subdivide(subdivide(bundle4, 0), 2)
    print("  4 parallel, two edges subdivided:", W(twice))
