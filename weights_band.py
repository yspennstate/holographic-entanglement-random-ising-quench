"""Search for a negative coefficient of theta_M(x) in xi = x - 1 among random even multigraphs of small bandwidth.

A graph is the union of a few random closed walks whose steps move by 1 to w places along a line of n vertices, so
every degree is even and the transfer method of weights_transfer.py applies at a cost linear in n.  No graph is
skipped except the disconnected ones, so series-parallel graphs (where the conjecture is proved) are included too.

usage: python weights_band.py [seconds] [seed]
"""
import random
import sys
import time

from weights_transfer import transfer


def random_graph(rng, n, width, walks, length):
    edges = []
    for _ in range(walks):
        v = rng.randrange(n)
        start, path = v, [v]
        for _ in range(length):
            choices = [u for u in range(max(0, v - width), min(n, v + width + 1)) if u != v]
            v = rng.choice(choices)
            path.append(v)
        # close the walk: go back to the start by steps of at most width
        while path[-1] != start:
            v = path[-1]
            step = max(-width, min(width, start - v))
            path.append(v + step)
        edges += [(a, b) for a, b in zip(path, path[1:]) if a != b]
    return edges


def connected(edges):
    seen = {edges[0][0]}
    todo = [edges[0][0]]
    adj = {}
    for a, b in edges:
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)
    while todo:
        for u in adj[todo.pop()]:
            if u not in seen:
                seen.add(u)
                todo.append(u)
    return len(seen) == len(adj)


if __name__ == "__main__":
    budget = float(sys.argv[1]) if len(sys.argv) > 1 else 120
    rng = random.Random(int(sys.argv[2]) if len(sys.argv) > 2 else 25122026)
    start = time.time()
    tested, worst, shapes = 0, None, {}
    while time.time() - start < budget:
        n = rng.randint(6, 14)
        width = rng.choice([2, 3])
        g = random_graph(rng, n, width, rng.randint(2, 5), rng.randint(3, 8))
        if len(g) < 3 or not connected(g):
            continue
        names = sorted({v for e in g for v in e})
        relabel = {v: i for i, v in enumerate(names)}
        g = [(relabel[a], relabel[b]) for a, b in g]
        p = transfer(g)
        low = min(p)
        tested += 1
        shapes[(len(names), len(g))] = shapes.get((len(names), len(g)), 0) + 1
        if worst is None or low < worst[0]:
            worst = (low, g)
        if low < 0:
            print("NEGATIVE", low, g, p, flush=True)
            break
    print(f"{tested} graphs, {len(shapes)} sizes, smallest coefficient seen {worst[0]}, "
          f"{time.time() - start:.0f} s", flush=True)
