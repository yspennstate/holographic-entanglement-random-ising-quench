"""Test: |sum over colourings| = (number of strongly connected orientations) / 2, on random multigraphs.

usage: python weights_orient.py [number of graphs]
"""
import random
import sys
from itertools import combinations, product

from weights import GRAPHS, W


def strongly_connected_orientations(edges):
    vertices = sorted({u for e in edges for u in e})
    count = 0
    for flips in product((0, 1), repeat=len(edges)):
        out, back = {u: [] for u in vertices}, {u: [] for u in vertices}
        for (u, v), f in zip(edges, flips):
            if f:
                u, v = v, u
            out[u].append(v)
            back[v].append(u)
        for arcs in (out, back):
            seen, todo = {vertices[0]}, [vertices[0]]
            while todo:
                for v in arcs[todo.pop()]:
                    if v not in seen:
                        seen.add(v)
                        todo.append(v)
            if len(seen) < len(vertices):
                break
        else:
            count += 1
    return count


def connected_random(rng, nv, ne):
    pairs = list(combinations(range(nv), 2))
    while True:
        edges = [rng.choice(pairs) for _ in range(ne)]
        seen = {0}
        for _ in range(nv):
            seen |= {b for e in edges if set(e) & seen for b in e}
        if len(seen) == nv:
            return edges


if __name__ == "__main__":
    for name, g in GRAPHS.items():
        print(f"{name:18s} W = {W(g):5d}  orientations/2 = {strongly_connected_orientations(g) / 2:g}")
    rng = random.Random(7)
    trials = int(sys.argv[1]) if len(sys.argv) > 1 else 400
    bad, odd_degrees, biggest = [], 0, 0
    for _ in range(trials):
        nv = rng.randint(2, 6)
        g = connected_random(rng, nv, rng.randint(max(nv - 1, 2), 9))
        degree = [sum(u in e for e in g) for u in range(nv)]
        odd_degrees += any(d % 2 for d in degree)
        a, b = W(g), strongly_connected_orientations(g)
        biggest = max(biggest, b)
        if 2 * abs(a) != b:
            bad.append((g, a, b))
    print(f"{trials} random connected multigraphs ({odd_degrees} with odd degrees, up to 9 edges, "
          f"largest orientation count {biggest}): {len(bad)} failures")
    for g, a, b in bad[:6]:
        print("  ", g, "W =", a, "orientations =", b)
