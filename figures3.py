"""Figures for the two threshold theorems (three parties at tau = 1/2, four at tau = 1).

usage: python figures3.py [--small]     writes out/t*.png and out/numbers3.json
Exact values are three- and four-qubit states built from products of cosines, so n can be large.
"""
import json
import pathlib
import sys
import time
from math import erfc, log, sqrt

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import fourparty as F
import regions as R
import transition as T

SMALL = "--small" in sys.argv
OUT = pathlib.Path(__file__).with_name("out")
OUT.mkdir(exist_ok=True)
numbers = {}


def draws(full):
    return max(4, full // 100) if SMALL else full


def save(name):
    plt.tight_layout()
    plt.savefig(OUT / f"{name}.png", dpi=170)
    plt.close()
    (OUT / "numbers3.json").write_text(json.dumps(numbers, indent=1))
    print(name, f"{time.time() - T0:.0f} s", flush=True)


def lam_of(tau, n):
    return sqrt(tau * log(n) / n)


def unit3(tau, n):
    return lam_of(tau, n) ** 4 * n ** -tau


def parts3(G, tau):
    """direct and bath term of the leading formula for three single qubits"""
    n = G.shape[1]
    x, y, z = G[0, 1], G[0, 2], G[1, 2]
    rest = np.ones(n, bool)
    rest[:3] = False
    g = [G[a, rest] @ G[b, rest] / sqrt(n) for a, b in ((0, 1), (0, 2), (1, 2))]
    direct = ((x * y) ** 2 + (x * z) ** 2 + (y * z) ** 2) / 2
    bath = -n ** (0.5 - tau) * (g[0] * y * z + g[1] * x * z + g[2] * x * y)
    return direct, bath


def phi_limit(s, rng, samples=100000):
    x, y, z = rng.standard_normal((3, samples))
    e2 = (x * y) ** 2 + (x * z) ** 2 + (y * z) ** 2
    arg = np.exp(s) * np.sqrt(e2) / 2 / sqrt(2)
    return float(np.mean([erfc(v) / 2 for v in arg[:20000]]))


T0 = time.time()
rng = np.random.default_rng(12)

# t01: failure probability of monogamy in the window
s_grid = np.linspace(-2.5, 2, 10)
plt.figure(figsize=(6, 4))
limit = [phi_limit(s, rng) for s in s_grid]
plt.plot(s_grid, limit, "k-", label="limit law")
numbers["t01_limit"] = limit
for n, many in ((10 ** 3, 2000), (10 ** 4, 1000), (10 ** 5, 400)):
    share = []
    for s in s_grid:
        tau = 0.5 + s / log(n)
        share.append(float(np.mean([T.minus_I3(T.draw(rng, n), lam_of(tau, n)) < 0
                                    for _ in range(draws(many))])))
    numbers[f"t01_n{n}"] = share
    plt.plot(s_grid, share, "o", label=f"$n={n}$")
plt.xlabel(r"$s$, where $\tau=1/2+s/\log n$")
plt.ylabel(r"share of draws with $-I_3<0$")
plt.legend()
save("t01_window")

# t02: exact against formula, draw by draw
plt.figure(figsize=(5, 5))
n = 10 ** 5
for tau, colour in ((0.4, "C0"), (0.5, "C1"), (0.8, "C2")):
    pairs = []
    for _ in range(draws(200)):
        G = T.draw(rng, n)
        pairs.append((sum(parts3(G, tau)), T.minus_I3(G, lam_of(tau, n)) / unit3(tau, n)))
    a, b = np.array(pairs).T
    plt.scatter(a, b, s=8, color=colour, label=rf"$\tau={tau}$")
lim = [-6, 10]
plt.plot(lim, lim, "k:", lw=1)
plt.xlim(lim)
plt.ylim(lim)
plt.xlabel("leading formula")
plt.ylabel(r"exact $-I_3/(\lambda^4n^{-\tau})$")
plt.legend()
save("t02_scatter")

# t03: the error of the formula against n
plt.figure(figsize=(6, 4))
ns = [10 ** 3, 3 * 10 ** 3, 10 ** 4, 3 * 10 ** 4, 10 ** 5, 3 * 10 ** 5]
for tau in (0.35, 0.5, 0.8):
    err = []
    for n in ns:
        e = []
        for _ in range(draws(100)):
            G = T.draw(rng, n)
            d, b = parts3(G, tau)
            e.append(abs(T.minus_I3(G, lam_of(tau, n)) / unit3(tau, n) - d - b) / (abs(d) + abs(b)))
        err.append(float(np.median(e)))
    numbers[f"t03_tau{tau}"] = err
    plt.loglog(ns, err, "o-", label=rf"$\tau={tau}$")
plt.xlabel(r"$n$")
plt.ylabel("median relative error of the formula")
plt.legend()
save("t03_error")

# t04: the two terms cross at tau = 1/2
plt.figure(figsize=(6, 4))
taus = np.linspace(0.2, 1.0, 17)
n = 10 ** 5
direct, bath = [], []
for tau in taus:
    d, b = zip(*[parts3(T.draw(rng, n), tau) for _ in range(draws(300))])
    direct.append(float(np.median(np.abs(d))) * unit3(tau, n))
    bath.append(float(np.median(np.abs(b))) * unit3(tau, n))
plt.semilogy(taus, direct, "o-", label="direct couplings (positive)")
plt.semilogy(taus, bath, "s-", label="through the other qubits (random sign)")
plt.axvline(0.5, color="k", ls=":", lw=1)
plt.xlabel(r"$\tau$")
plt.ylabel(r"median size of the term in $-I_3$")
plt.legend()
save("t04_crossing")

# t05: step in tau
plt.figure(figsize=(6, 4))
taus = np.linspace(0.2, 1.0, 17)
for n, many in ((10 ** 3, 1000), (10 ** 4, 600), (10 ** 5, 300)):
    share = [float(np.mean([T.minus_I3(T.draw(rng, n), lam_of(t, n)) < 0 for _ in range(draws(many))]))
             for t in taus]
    numbers[f"t05_n{n}"] = share
    plt.plot(taus, share, "o-", label=f"$n={n}$")
plt.axvline(0.5, color="k", ls=":", lw=1)
plt.axhline(0.5, color="gray", ls=":", lw=1)
plt.xlabel(r"$\tau$")
plt.ylabel(r"share of draws with $-I_3<0$")
plt.legend()
save("t05_step")

# t06: regions of two qubits
plt.figure(figsize=(5, 5))
n = 10 ** 4
for tau, colour in ((0.5, "C1"), (0.8, "C2")):
    pairs = []
    for _ in range(draws(60)):
        G = R.draw(rng, n)
        pairs.append((R.formula(G, (tau - 0.5) * log(n)), R.minus_I3(G, lam_of(tau, n)) / unit3(tau, n)))
    a, b = np.array(pairs).T
    plt.scatter(a, b, s=10, color=colour, label=rf"$\tau={tau}$")
    numbers[f"t06_tau{tau}_median_gap"] = float(np.median(np.abs(a - b) / np.abs(a)))
hi = max(plt.xlim()[1], plt.ylim()[1])
plt.plot([0, hi], [0, hi], "k:", lw=1)
plt.xlabel("leading formula")
plt.ylabel(r"exact $-I_3/(\lambda^4n^{-\tau})$, two-qubit regions")
plt.legend()
save("t06_regions")


def formula4(G, tau):
    n = G.shape[1]
    return lam_of(tau, n) ** 2 * n ** tau * F.star_invariant(G) / 2 + 2 * F.cycles(G)


def unit4(tau, n):
    return n ** (-2 * tau) * lam_of(tau, n) ** 4


# t07: four qubits, exact against formula
plt.figure(figsize=(5, 5))
n = 3000
for tau, colour in ((0.7, "C0"), (1.0, "C1")):
    pairs = []
    for _ in range(draws(150)):
        G = F.draw(rng, n)
        pairs.append((formula4(G, tau), F.information4(G, lam_of(tau, n)) / unit4(tau, n)))
    a, b = np.array(pairs).T
    plt.scatter(a, b, s=8, color=colour, label=rf"$\tau={tau}$")
plt.xscale("symlog")
plt.yscale("symlog")
lim = [-100, 1000]
plt.plot(lim, lim, "k:", lw=1)
plt.xlabel("two leading terms")
plt.ylabel(r"exact $I_4/(\alpha^4\lambda^4)$")
plt.legend()
save("t07_four_scatter")

# t08: the sign of I4 against tau
plt.figure(figsize=(6, 4))
taus = np.linspace(0.6, 1.4, 17)
for n, many in ((10 ** 3, 1000), (3000, 400)):
    share = [float(np.mean([F.information4(F.draw(rng, n), lam_of(t, n)) < 0 for _ in range(draws(many))]))
             for t in taus]
    numbers[f"t08_n{n}"] = share
    plt.plot(taus, share, "o-", label=f"$n={n}$")
plt.axhline(0.543, color="gray", ls=":", lw=1)
plt.axvline(1.0, color="k", ls=":", lw=1)
plt.xlabel(r"$\tau$")
plt.ylabel(r"share of draws with $I_4<0$")
plt.legend()
save("t08_four_sign")

# t09: the law of the cycle sum is not symmetric
q = rng.standard_normal((4, 4, draws(2_000_000)))
q4 = (q[0, 2] * q[1, 2] * q[1, 3] * q[0, 3] + q[0, 1] * q[1, 2] * q[2, 3] * q[0, 3]
      + q[0, 1] * q[1, 3] * q[2, 3] * q[0, 2])
numbers["t09_P_negative"] = float(np.mean(q4 < 0))
plt.figure(figsize=(6, 4))
bins = np.linspace(-6, 6, 121)
plt.hist(q4, bins, density=True, alpha=0.8, label=r"$H_T$")
plt.hist(-q4, bins, density=True, histtype="step", color="k", label=r"$-H_T$")
plt.yscale("log")
plt.xlabel("sum of the three cycle products")
plt.ylabel("density")
plt.legend()
save("t09_cycles")

# t10: larger regions cross earlier (limit law only)
plt.figure(figsize=(6, 4))
u = np.linspace(-3, 3, 25)
for size, many in ((1, 4000), (2, 3000), (4, 1500), (8, 600), (16, 200)):
    stats = []
    for _ in range(draws(many)):
        m = rng.standard_normal((3, size, size))       # couplings between the three pairs of regions
        ab, ac, bc = m[0], m[1], m[2]
        E = (np.sum(np.sum(ab ** 2, 1) * np.sum(ac ** 2, 1)) + np.sum(np.sum(ab ** 2, 0) * np.sum(bc ** 2, 1))
             + np.sum(np.sum(ac ** 2, 0) * np.sum(bc ** 2, 0)))
        V = np.sum((ac @ bc.T) ** 2) + np.sum((ab @ bc) ** 2) + np.sum((ab.T @ ac) ** 2)
        stats.append(E / (2 * sqrt(V)))
    stats = np.array(stats)
    shift = -1.5 * log(size)
    plt.plot(u, [float(np.mean([erfc(np.exp(shift + v) * c / sqrt(2)) / 2 for c in stats])) for v in u],
             label=rf"regions of $\ell={size}$")
plt.plot(u, [erfc(sqrt(3) / 2 * np.exp(v) / sqrt(2)) / 2 for v in u], "k--", label="large regions")
plt.xlabel(r"$u$, where $s=-\frac{3}{2}\log\ell+u$")
plt.ylabel(r"limit probability of $-I_3<0$")
plt.legend()
save("t10_large_regions")

# t11: when each quantity takes its gravity sign
plt.figure(figsize=(6.5, 3.8))
n = 10 ** 6
taus = np.linspace(0.05, 1.5, 100)
lam2 = taus * np.log(n) / n
alpha2 = n ** -taus
plt.semilogy(taus, alpha2 * lam2 * n, "C0", label=r"$I_2$: indirect / direct $=\alpha^2\lambda^2n$")
plt.semilogy(taus, alpha2 * sqrt(n), "C1", label=r"$I_3$: indirect / direct $=\alpha^2\sqrt{n}$")
plt.semilogy(taus, alpha2 / lam2, "C2", label=r"$I_4$: indirect / direct $=\alpha^2/\lambda^2$")
for t, c in ((0.5, "C1"), (1.0, "C2")):
    plt.axvline(t, color=c, ls=":", lw=1)
plt.axhline(1, color="k", lw=0.6)
plt.ylim(1e-4, 1e6)
plt.xlabel(r"$\tau$")
plt.ylabel(r"ratio of the two terms ($n=10^6$)")
plt.legend(fontsize=8)
save("t11_three_times")
