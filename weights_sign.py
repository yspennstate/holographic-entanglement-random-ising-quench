"""Signs of W(M) = (-1)^|E| chi_M'(1) on random connected even multigraphs (unions of random cycles).

usage: python weights_sign.py [trials]
"""
import random
import sys

from weights import W


def even_graph(rng):
    nv = rng.randint(2, 6)
    while True:
        edges = []
        while len(edges) < rng.randint(3, 10):
            walk = rng.sample(range(nv), rng.randint(2, nv))
            edges += [tuple(sorted((walk[i - 1], walk[i]))) for i in range(len(walk))]
        if len(edges) > 11:
            continue
        seen = {edges[0][0]}
        for _ in range(nv):
            seen |= {b for e in edges if set(e) & seen for b in e}
        if seen == {u for e in edges for u in e}:
            return tuple(sorted(edges))


if __name__ == "__main__":
    rng = random.Random(11)
    seen, signs = set(), {1: 0, 0: 0, -1: 0}
    examples = []
    for _ in range(int(sys.argv[1]) if len(sys.argv) > 1 else 1500):
        g = even_graph(rng)
        if g in seen:
            continue
        seen.add(g)
        value = W(list(g))
        signs[(value > 0) - (value < 0)] += 1
        if value <= 0 and len(examples) < 4:
            examples.append((g, value))
    print(f"{len(seen)} distinct labelled even multigraphs up to 11 edges: "
          f"{signs[1]} positive, {signs[0]} zero, {signs[-1]} negative")
    for g, value in examples:
        print("  ", g, value)
