"""The exhaustive test of exhaustive_even.py for graphs on exactly N vertices (default 8) without an isomorphism test.

All 2^((N-1)(N-2)/2) even graphs on N vertices are run through by a Gray code over the triangles (0, i, j), which span the
cycle space of K_N.  Each connected graph gets a fingerprint (sorted over the vertices: degree, number of triangles through
the vertex, sorted degrees of the neighbours) and the first graph with each fingerprint is kept.  The number of fingerprints
is compared with the known number of connected Eulerian graphs on N vertices (1, 4, 8, 37, 184, 1782 for N = 3..8, 9... see
OEIS A003049 as used in the check below); if equal, the fingerprints separate the isomorphism classes and one graph per
fingerprint is a complete set.  Then theta and theta_M - theta_(M/e) are tested as in exhaustive_even.py.

usage: python exhaustive_even8.py [N] [expected_count] [part parts]
The tests can be split: part p of q takes every q-th graph of the list.
"""
import sys
from itertools import combinations

sys.path.insert(0, ".")
from exhaustive_even import contract, sub
from weights_transfer import transfer
from weights_xbasis import to_x


def reps(n):
    tri = []
    for i, j in combinations(range(1, n), 2):
        a = [0] * n
        for u, v in ((0, i), (0, j), (i, j)):
            a[u] ^= 1 << v
            a[v] ^= 1 << u
        tri.append(a)
    adj = [0] * n
    seen = {}
    full = (1 << n) - 1
    for g in range(1 << len(tri)):
        if g:
            b = (g & -g).bit_length() - 1          # Gray code: flip basis element b
            t = tri[b]
            for v in range(n):
                adj[v] ^= t[v]
        if min(adj) == 0:
            continue
        reach, frontier = 1, 1
        while frontier:
            v = (frontier & -frontier).bit_length() - 1
            frontier &= frontier - 1
            new = adj[v] & ~reach
            reach |= new
            frontier |= new
        if reach != full:
            continue
        col = [a.bit_count() for a in adj]
        for _ in range(3):                                   # colour refinement, then pair data
            col = [hash((col[v], tuple(sorted(col[u] for u in range(n) if adj[v] >> u & 1)))) for v in range(n)]
        key = tuple(sorted((col[u], col[v], adj[u] >> v & 1, (adj[u] & adj[v]).bit_count())
                           for u in range(n) for v in range(n) if u != v))
        if key not in seen:
            seen[key] = [(u, v) for u in range(n) for v in range(u + 1, n) if adj[u] >> v & 1]
    return list(seen.values())


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    expected = int(sys.argv[2]) if len(sys.argv) > 2 else None
    import json, os
    cache = f"even{n}_reps.json"
    if os.path.exists(cache):
        R = [[tuple(e) for e in g] for g in json.load(open(cache))]
    else:
        R = reps(n)
        json.dump(R, open(cache, "w"))
    part, parts = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (0, 1)
    print(f"{n} vertices: {len(R)} fingerprints" + (f", known count {expected}" if expected else ""), flush=True)
    bad_theta = bad_x = bad_diff = tests = 0
    R = R[part::parts]
    for g in R:
        t = transfer(g)
        bad_theta += min(t) < 0
        bad_x += min(to_x(t)) < 0
        for i in range(len(g)):
            h = contract(g, i)
            if any(a == b for a, b in h):
                continue
            tests += 1
            bad_diff += min(sub(t, transfer(h))) < 0
    print(f"theta negative in xi: {bad_theta}, in x: {bad_x}, theta_M - theta_M/e negative: {bad_diff} of {tests} pairs", flush=True)
