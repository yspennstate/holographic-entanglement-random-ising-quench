"""Exhaustive test on small even multigraphs: every connected even multigraph on N vertices whose edge multiplicities
are at most K (no loops), up to relabelling of the vertices.  Tests that theta_M has no negative coefficient in powers of
xi = x - 1 or of x, and that theta_M - theta_(M/e) has none for every edge e of multiplicity one (contracting it makes no
loop; for the others contraction makes loops, which are not covered here).

usage: python exhaustive_multi.py N K      e.g.  4 4   and   5 2
"""
import sys
from itertools import combinations, permutations, product

sys.path.insert(0, ".")
from exhaustive_even import contract, sub
from weights_transfer import transfer
from weights_xbasis import to_x


def multigraphs(n, k):
    pairs = list(combinations(range(n), 2))
    perms = list(permutations(range(n)))
    seen = set()
    for mult in product(range(k + 1), repeat=len(pairs)):
        deg = [0] * n
        for (a, b), m in zip(pairs, mult):
            deg[a] += m
            deg[b] += m
        if any(d % 2 or d == 0 for d in deg):
            continue
        # connected?
        reach, todo = {0}, [0]
        while todo:
            v = todo.pop()
            for (a, b), m in zip(pairs, mult):
                if m and (a == v or b == v):
                    u = b if a == v else a
                    if u not in reach:
                        reach.add(u)
                        todo.append(u)
        if len(reach) != n:
            continue
        d = dict(zip(pairs, mult))
        key = min(tuple(sorted((tuple(sorted((s[a], s[b]))), m) for (a, b), m in d.items() if m)) for s in perms)
        if key in seen:
            continue
        seen.add(key)
        yield [e for p, m in zip(pairs, mult) for e in [p] * m]


if __name__ == "__main__":
    n, k = int(sys.argv[1]), int(sys.argv[2])
    graphs = bad_xi = bad_x = bad_diff = tests = 0
    for g in multigraphs(n, k):
        graphs += 1
        t = transfer(g)
        bad_xi += min(t) < 0
        bad_x += min(to_x(t)) < 0
        for i, e in enumerate(g):
            if g.count(e) != 1:
                continue
            h = contract(g, i)
            if any(a == b for a, b in h):
                continue
            tests += 1
            bad_diff += min(sub(t, transfer(h))) < 0
    print(f"{n} vertices, multiplicities <= {k}: {graphs} graphs up to relabelling, theta negative in xi: {bad_xi}, "
          f"in x: {bad_x}, theta_M - theta_M/e negative: {bad_diff} of {tests} pairs", flush=True)
