"""Pictures for the section on positive coefficients: they need only the transfer method of weights_transfer.py.

g01_growth      W(M)^(1/|V|) against |V| for four families of long even graphs
g02_coefficients  coefficients of theta_M for three graphs, in powers of x - 1 and of x
g03_coverage    sizes of the graphs on which the coefficient tests were run
g04_bounds      where log2 W lies between the bounds E - V and E - 1 of the series-parallel theorem
g05_zeros       zeros of theta_M in the complex plane of x for random even graphs

usage: python figures4.py [graphs]   (default 6000 random graphs, about a minute; writes figures/g0*.png and numbers4.json)
"""
import json
import math
import random
import sys
from math import comb

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from weights_transfer import transfer, squared_cycle, doubled_rung_prism, torus_grid, chain_of_k5
import weights_band as wb

NUMBERS = {}


def to_x(c):
    out = [0] * len(c)
    for k, ck in enumerate(c):
        for j in range(k + 1):
            out[j] += ck * comb(k, j) * (-1) ** (k - j)
    return out


def save(name):
    plt.tight_layout()
    plt.savefig("figures/%s.png" % name, dpi=170)
    plt.close()


def growth():
    families = [("squared cycle", squared_cycle, range(8, 61, 4)),
                ("doubled-rung prism", doubled_rung_prism, range(6, 25, 2)),
                ("torus $C_3\\times C_n$", lambda n: torus_grid(3, n), range(4, 10)),
                ("ring of $K_5$", chain_of_k5, range(3, 11))]
    plt.figure(figsize=(6.2, 4.0))
    for name, make, sizes in families:
        xs, ys = [], []
        for n in sizes:
            g = make(n)
            v = len({a for e in g for a in e})
            w = transfer(g)[0] // 2
            xs.append(v)
            ys.append(math.exp(math.log(w) / v))
        plt.plot(xs, ys, "o-", label=name)
        NUMBERS["growth_" + name] = [xs, ys]
    plt.xlabel("number of vertices $|V|$")
    plt.ylabel("$W(M)^{1/|V|}$")
    plt.legend(fontsize=8)
    save("g01_growth")


def coefficients():
    graphs = [("cycle $C_6$", [(i, (i + 1) % 6) for i in range(6)]),
              ("doubled $C_4$", [(i, (i + 1) % 4) for i in range(4)] * 2),
              ("$K_5$", [(a, b) for a in range(5) for b in range(a + 1, 5)])]
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.6), sharey=True)
    width = 0.27
    for k, (name, g) in enumerate(graphs):
        c = transfer(g)
        cx = to_x(c)
        NUMBERS["coefficients_" + name] = [c, cx]
        for ax, data in ((axes[0], c), (axes[1], cx)):
            idx = np.arange(len(data))
            ax.bar(idx + (k - 1) * width, [max(v, 0.5) for v in data], width, label=name)
    for ax, title in ((axes[0], "coefficients of $(x-1)^k$"), (axes[1], "coefficients of $x^k$")):
        ax.set_yscale("log")
        ax.set_xlabel("$k$")
        ax.set_title(title, fontsize=10)
    axes[0].set_ylabel("coefficient of $\\theta_M$ (a zero is drawn at 0.5)")
    axes[0].legend(fontsize=8)
    save("g02_coefficients")


def random_graphs(count, seed):
    rng = random.Random(seed)
    out = []
    while len(out) < count:
        n = rng.randint(6, 16)
        g = wb.random_graph(rng, n, rng.choice([2, 3]), rng.randint(2, 5), rng.randint(3, 8))
        if len(g) < 3 or not wb.connected(g):
            continue
        names = sorted({v for e in g for v in e})
        r = {v: i for i, v in enumerate(names)}
        g = [(r[a], r[b]) for a, b in g]
        out.append((len(names), len(g), transfer(g)))
    return out


def coverage_bounds_zeros(data):
    plt.figure(figsize=(5.6, 4.0))
    vs = [d[0] for d in data]
    es = [d[1] for d in data]
    plt.scatter(vs, es, s=5, alpha=0.35, color="tab:blue")
    plt.xlabel("number of vertices $|V|$")
    plt.ylabel("number of edges $|E|$")
    NUMBERS["coverage_graphs"] = len(data)
    NUMBERS["min_xi_coefficient"] = min(min(c) for v, e, c in data)
    NUMBERS["min_x_coefficient"] = min(min(to_x(c)) for v, e, c in data)
    NUMBERS["vertices_range"] = [min(vs), max(vs)]
    save("g03_coverage")

    ys = []
    for v, e, c in data:
        w = c[0] // 2
        ys.append((math.log2(w) - (e - v)) / (v - 1))
    plt.figure(figsize=(5.6, 4.0))
    plt.scatter(vs, ys, s=5, alpha=0.35, color="tab:green")
    plt.axhline(0, color="k", lw=0.8)
    plt.axhline(1, color="k", lw=0.8)
    plt.xlabel("number of vertices $|V|$")
    plt.ylabel("$(\\log_2 W-(|E|-|V|))/(|V|-1)$")
    NUMBERS["bounds_min_max"] = [min(ys), max(ys)]
    save("g04_bounds")

    rng = random.Random(1)
    sample = rng.sample(data, min(len(data), 400))
    R = 12.0
    re, im, total, outside, positive_real, mincoef = [], [], 0, 0, 0, 10 ** 9
    right_all, right_drawn = 0, 0
    for v, e, c in sample:
        cx = to_x(c)
        mincoef = min(mincoef, min(cx))
        for z in np.roots(cx[::-1]):
            total += 1
            if z.real > 0:
                right_all += 1
            if abs(z.imag) < 1e-7 * max(1.0, abs(z)) and z.real > 0:
                positive_real += 1
            if abs(z) <= R:
                right_drawn += z.real > 0
                re.append(z.real)
                im.append(z.imag)
            else:
                outside += 1
    plt.figure(figsize=(5.6, 5.0))
    plt.scatter(re, im, s=3, alpha=0.3, color="tab:red")
    plt.axvline(0, color="k", lw=0.6)
    plt.axhline(0, color="k", lw=0.6)
    plt.xlim(-R, R)
    plt.ylim(-R, R)
    plt.gca().set_aspect("equal")
    plt.xlabel("real part of $x$")
    plt.ylabel("imaginary part of $x$")
    NUMBERS["zeros_total"] = total
    NUMBERS["zeros_right_half_all"] = right_all
    NUMBERS["zeros_right_half_drawn"] = int(right_drawn)
    NUMBERS["zeros_outside_window"] = outside
    NUMBERS["zeros_window_radius"] = R
    NUMBERS["zeros_positive_real"] = positive_real
    NUMBERS["zeros_min_x_coefficient"] = mincoef
    NUMBERS["zeros_graphs"] = len(sample)
    save("g05_zeros")


if __name__ == "__main__":
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 6000
    growth()
    coefficients()
    data = random_graphs(count, 20261225)
    coverage_bounds_zeros(data)
    json.dump(NUMBERS, open("numbers4.json", "w"))
    print({k: v for k, v in NUMBERS.items() if not k.startswith(("growth", "coefficients"))})
