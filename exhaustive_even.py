"""Exhaustive test of the contraction conjecture on every connected even simple graph with at most N vertices.
For each graph M and each edge e: theta_M and theta_M - theta_(M/e) have no negative coefficient in powers of xi = x - 1,
and the same in powers of x.  Graphs up to isomorphism (networkx), theta from weights_transfer.transfer.

usage: python exhaustive_even.py [N]      (default 7)
"""
import sys
from itertools import combinations
import networkx as nx
sys.path.insert(0, ".")
from weights_transfer import transfer
from weights_xbasis import to_x


def even_graphs(n):
    pairs = list(combinations(range(n), 2))
    # cycle space of K_n: all edge sets with even degrees, built from triangles (0,i,j) and a basis sweep
    basis = []
    idx = {p: k for k, p in enumerate(pairs)}
    for i, j in combinations(range(1, n), 2):
        m = 0
        for p in ((0, i), (0, j), (i, j)):
            m |= 1 << idx[p]
        basis.append(m)
    seen = {}
    for mask in range(1 << len(basis)):
        e = 0
        for b in range(len(basis)):
            if mask >> b & 1:
                e ^= basis[b]
        edges = [pairs[k] for k in range(len(pairs)) if e >> k & 1]
        if len(edges) < 3:
            continue
        G = nx.Graph(edges)
        if G.number_of_nodes() != n and False:
            continue
        if not nx.is_connected(G):
            continue
        h = (G.number_of_nodes(), G.number_of_edges(), nx.weisfeiler_lehman_graph_hash(G, iterations=3))
        bucket = seen.setdefault(h, [])
        if not any(nx.is_isomorphic(G, H) for H in bucket):
            bucket.append(G)
            yield list(G.edges())


def contract(edges, i):
    u, v = edges[i]
    out = []
    for k, (a, b) in enumerate(edges):
        if k == i:
            continue
        a = u if a == v else a
        b = u if b == v else b
        out.append((a, b))
    return out


def sub(p, q):
    n = max(len(p), len(q))
    return [(p[k] if k < len(p) else 0) - (q[k] if k < len(q) else 0) for k in range(n)]


if __name__ == "__main__":
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 7
    for n in range(3, N + 1):
        graphs = bad_theta = bad_diff = bad_x = tests = 0
        for g in even_graphs(n):
            graphs += 1
            t = transfer(g)
            bad_theta += min(t) < 0
            bad_x += min(to_x(t)) < 0
            for i in range(len(g)):
                loops = [e for e in contract(g, i) if e[0] == e[1]]
                h = [e for e in contract(g, i) if e[0] != e[1]]
                if loops:      # loops multiply theta by 2 each; contraction of a simple graph has none
                    continue
                d = sub(t, transfer(h))
                tests += 1
                bad_diff += min(d) < 0
        print(f"{n} vertices: {graphs} connected even graphs up to isomorphism, theta negative in xi: {bad_theta}, "
              f"in x: {bad_x}, theta_M - theta_M/e negative: {bad_diff} of {tests} pairs", flush=True)
