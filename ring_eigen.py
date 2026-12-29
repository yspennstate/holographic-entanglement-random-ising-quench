"""Eigenvalues of one K5 block in the ring of K5 blocks, as functions of the number of colours x.

With roots r in R_x (the x(x-1) vectors e_a - e_b) and G(u,v) = <u,v>, one block with glue vertices r, r' has the value
    B(r, r') = <r, r'> * 2^-3 * tr((F G)^3),   F = diag(<r,u><r',u>),
because the three inner vertices u, v, w see both glue vertices and each other, and tr(FGFGFG) is the sum over u, v, w
of f(u) f(v) f(w) G(u,v) G(v,w) G(w,u).  The ring of c blocks has Z = tr((B/2)^c).

The program prints the distinct eigenvalues of B/2 with their multiplicities for x = 4..14, interpolates each of the
three eigenvalue branches by a polynomial in x from the points x = 4..10, and checks the polynomial on x = 11..14.
At x = 1 the polynomials give l0 = l2 = 472, l1 = 380 and l0' - l2' = 184, hence W = Z'(1) = 184 c 472^(c-1) + 380^c
- 472^c/2.

usage: python ring_eigen.py
"""
from fractions import Fraction

import numpy as np


def roots(x):
    out = []
    for a in range(x):
        for b in range(x):
            if a != b:
                v = np.zeros(x)
                v[a], v[b] = 1, -1
                out.append(v)
    return np.array(out)


def block_matrix(x):
    """B/2 as a matrix on R_x.  B is invariant under permuting the colours, so only the row of r0 = e_0 - e_1 is summed;
    the other rows are copies of it moved by a permutation that takes (0, 1) to (a, b)."""
    R = roots(x)
    n = len(R)
    index = {(a, b): k for k, (a, b) in enumerate((a, b) for a in range(x) for b in range(x) if a != b)}
    G = R @ R.T
    row = np.zeros(n)
    for j in range(n):
        f = G[0] * G[j]
        M = f[:, None] * G
        row[j] = G[0, j] * np.trace(M @ M @ M) / 8
    pairs = list(index)
    B = np.zeros((n, n))
    for (a, b), i in index.items():
        rest = [c for c in range(x) if c not in (a, b)]
        sigma = [a, b] + rest
        for jj, (c, d) in enumerate(pairs):
            B[i, index[(sigma[c], sigma[d])]] = row[jj]
    return B / 2


def eigen_branches(x):
    w = np.sort(np.linalg.eigvals(block_matrix(x)).real)
    values, counts = [], []
    for v in w:
        if values and abs(v - values[-1]) < 1e-6 * max(1, abs(v)):
            counts[-1] += 1
        else:
            values.append(float(v))
            counts.append(1)
    return [(round(v), c) for v, c in zip(values, counts) if abs(v) > 1e-6]


def lagrange(points):
    """exact polynomial through the points as a list of Fractions (lowest degree first)"""
    n = len(points)
    coeffs = [Fraction(0)] * n
    for i, (xi, yi) in enumerate(points):
        num, den = [Fraction(1)], Fraction(1)
        for j, (xj, _) in enumerate(points):
            if j != i:
                num = [Fraction(0)] + num
                for k in range(len(num) - 1):
                    num[k] -= xj * num[k + 1]
                den *= xi - xj
        for k in range(n):
            coeffs[k] += yi * num[k] / den
    return coeffs


def value(c, x):
    return sum(a * x ** k for k, a in enumerate(c))


if __name__ == "__main__":
    table = {}
    for x in range(4, 15):
        table[x] = eigen_branches(x)
        print(x, table[x], flush=True)
    # branch by multiplicity: 1, x-1, x(x-3)/2
    branch = {0: {}, 1: {}, 2: {}}
    for x, eig in table.items():
        for v, m in eig:
            if m == 1:
                branch[0][x] = v
            elif m == x - 1:
                branch[1][x] = v
            elif m == x * (x - 3) // 2:
                branch[2][x] = v
    for k in range(3):
        pts = [(x, branch[k][x]) for x in range(4, 11) if x in branch[k]]
        c = lagrange(pts)
        ok = all(value(c, x) == branch[k][x] for x in branch[k])
        deriv = sum(a * j for j, a in enumerate(c) if j) if False else sum(j * a for j, a in enumerate(c))
        print(f"lambda_{k}: degree {max(i for i, a in enumerate(c) if a != 0)}, matches all computed x: {ok}, "
              f"value at 1 = {value(c, 1)}, derivative at 1 = {deriv}")
        print("   coefficients (x^0 first):", [str(a) for a in c])
