"""Second set of figures for the note on holographic inequalities after a random Ising quench.

    python figures2.py          figures f09 to f25 and figures/numbers2.json
    python figures2.py --small  a quick self-test at tiny sizes

Uses figures.py. Exact states have at most 14 qubits; large n uses only the couplings leaving
the regions.
"""
from itertools import combinations, permutations
from math import log
import json
import sys

import numpy as np

from figures import (NUMBERS, OUT, Quench, entropies, graph_weights, interactions, mmi_margin,
                     os, pair_correction, plt, product_entropies, save, subsets, symmetric)

SMALL = "--small" in sys.argv
TAUS = [1.0, 2.0] if SMALL else [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0]
NS = [6, 8] if SMALL else [8, 10, 12, 14]
DRAWS = 2 if SMALL else 40
NTOP = NS[-1]
TOL = -2e-6


def blocks(q, psi, groups):
    """entropies of all unions of the given groups of qubits"""
    N = len(groups)
    out = {frozenset(): 0.0}
    for X in subsets(N):
        out[X] = q.entropy(psi, [s for b in sorted(X) for s in groups[b]])
    return out


def triples(S, N):
    """-I3 of every triple of regions"""
    J = interactions(S, N)
    return [J[T] for T in J if len(T) == 3]


def cyclic5_margin(S, pure):
    """smallest slack of the five-party cyclic inequality over all labellings, purifier included"""
    parties = 5 if pure else 6

    def ent(X):
        X = frozenset(X)
        if not pure and 5 in X:
            X = frozenset(range(5)) - X
        return S[X]

    worst = np.inf
    for order in permutations(range(parties), 5):
        if order[0] != min(order):
            continue
        lhs = sum(ent([order[i], order[(i + 1) % 5], order[(i + 2) % 5]]) for i in range(5))
        rhs = sum(ent([order[i], order[(i + 1) % 5]]) for i in range(5)) + ent(order)
        worst = min(worst, lhs - rhs)
    return worst


def states(n, tau, seed, couplings=None, draws=DRAWS):
    q = Quench(n)
    rng = np.random.default_rng(seed + n)
    for _ in range(draws):
        G = symmetric(rng, n) if couplings is None else couplings(rng, n)
        yield q, G, q.state(G, tau)


def singles(N, size=1):
    return [list(range(size * b, size * (b + 1))) for b in range(N)]


def line_plot(name, xs, series, xlabel, ylabel, logy=False, logx=False, vline=None):
    plt.figure(figsize=(6.4, 4.2))
    for label, ys in series:
        plt.plot(xs, ys, "o-", label=label)
    if vline is not None:
        plt.axvline(vline, color="gray", ls=":")
    if logy:
        plt.yscale("log")
    if logx:
        plt.xscale("log")
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.legend(fontsize=8)
    save(name)


# ----------------------------------------------------------------------------- exact states
def triple_statistics():
    store = {}
    for n in NS:
        for tau in TAUS:
            exact, product = [], []
            for q, G, psi in states(n, tau, 900):
                exact.extend(triples(entropies(q, psi, 4, 1), 4))
                product.extend(triples(product_entropies(G, n, tau, 4, 1), 4))
            store[n, tau] = (np.array(exact), np.array(product))
            print("triples", n, tau, flush=True)

    mid = TAUS[len(TAUS) // 2] if SMALL else 1.5
    plt.figure(figsize=(5.4, 4.6))
    e, p = store[NTOP, mid]
    plt.plot(p, e, ".", ms=5)
    top = max(e.max(), p.max())
    plt.plot([0, top], [0, top], "k--", lw=0.8)
    plt.xlabel("$-I_3$ from the product part")
    plt.ylabel("$-I_3$ of the exact state")
    plt.title(f"n = {NTOP}, $\\tau$ = {mid}", fontsize=9)
    save("f09_scatter")

    plt.figure(figsize=(6.4, 4.2))
    for tau in ([1.0, 2.0] if SMALL else [0.25, 1.0, 2.5]):
        plt.hist(store[NTOP, tau][0], bins=30, histtype="step", density=True, label=f"$\\tau$ = {tau}")
    plt.axvline(0, color="black", lw=0.8)
    plt.xlabel("$-I_3$ of three single qubits")
    plt.ylabel("density")
    plt.legend()
    save("f10_histogram")

    line_plot("f11_share_negative", TAUS,
              [(f"n = {n}", [(store[n, t][0] < TOL).mean() for t in TAUS]) for n in NS],
              "$\\tau$", "share of triples violating monogamy", vline=1)
    NUMBERS["share_triples_violating"] = {
        f"n={n} tau={t}": float((store[n, t][0] < TOL).mean()) for n in NS for t in TAUS}


def two_qubit_regions():
    ns = NS if SMALL else [10, 12, 14]
    series = []
    for n in ns:
        share = []
        for tau in TAUS:
            values = []
            for q, G, psi in states(n, tau, 901):
                values.extend(triples(blocks(q, psi, singles(3, 2)), 3))
            share.append(float(np.mean(np.array(values) < TOL)))
        series.append((f"n = {n}", share))
        print("pairs", n, flush=True)
    line_plot("f12_two_qubit_regions", TAUS, series, "$\\tau$",
              "share of draws violating monogamy, regions of two qubits", vline=1)


def five_regions():
    ns = NS[-2:]
    series = []
    for n in ns:
        inside = []
        for tau in TAUS:
            ok = [cyclic5_margin(blocks(q, psi, singles(5)), n == 5) >= 5 * TOL
                  for q, G, psi in states(n, tau, 902)]
            inside.append(float(np.mean(ok)))
        series.append((f"n = {n}", inside))
        print("five", n, flush=True)
    line_plot("f13_cyclic_five", TAUS, series, "$\\tau$",
              "share obeying the cyclic inequality", vline=1)
    NUMBERS["cyclic_five"] = {name: values for name, values in series}


def large_regions():
    n = 8 if SMALL else 12
    cases = [("one qubit each", singles(3, 1)), ("n/6 qubits each", singles(3, n // 6)),
             ("n/4 qubits each", singles(3, n // 4)), ("n/3 qubits each", singles(3, n // 3))]
    series = []
    for label, groups in cases:
        share = []
        for tau in TAUS:
            values = [triples(blocks(q, psi, groups), 3)[0] for q, G, psi in states(n, tau, 903)]
            share.append(float(np.mean(np.array(values) < TOL)))
        series.append((label, share))
        print("large", label, flush=True)
    line_plot("f14_large_regions", TAUS, series, "$\\tau$",
              f"share of draws violating monogamy, n = {n}", vline=1)
    NUMBERS["large_regions"] = dict(series)


def sparse_and_equal():
    n = NTOP

    def sparse(d):
        def draw(rng, size):
            mask = np.zeros((size, size), bool)
            for i in range(size):
                others = np.delete(np.arange(size), i)
                mask[i, rng.choice(others, size=min(d, size - 1), replace=False)] = True
            mask |= mask.T
            return symmetric(rng, size) * mask
        return draw

    series = []
    for d in (1, 2, 4, n - 1):
        share = []
        for tau in TAUS:
            values = []
            for q, G, psi in states(n, tau, 904, couplings=sparse(d)):
                values.extend(triples(entropies(q, psi, 4, 1), 4))
            share.append(float(np.mean(np.array(values) < TOL)))
        series.append((f"each qubit chooses {d}", share))
        print("sparse", d, flush=True)
    line_plot("f15_sparse", TAUS, series, "$\\tau$",
              f"share of triples violating monogamy, n = {n}", vline=1)

    random_mean, equal = [], []
    for tau in TAUS:
        random_mean.append(float(np.mean([v for q, G, psi in states(n, tau, 905)
                                          for v in triples(entropies(q, psi, 3, 1), 3)])))
        q = Quench(n)
        G = np.ones((n, n)) - np.eye(n)
        equal.append(triples(entropies(q, q.state(G, tau), 3, 1), 3)[0])
    line_plot("f16_equal_couplings", TAUS,
              [("random couplings, mean", random_mean), ("all couplings equal", equal)],
              "$\\tau$", f"$-I_3$ of three qubits, n = {n}", vline=1)
    NUMBERS["equal_couplings_minus_I3"] = equal


def correction_figures():
    n, tau = NTOP, 1.5
    sizes = list(range(1, n // 2 + 1))
    mean, pairs = np.zeros(len(sizes)), np.zeros(len(sizes))
    lam = (tau * log(n) / n) ** 0.5
    count = 0
    for q, G, psi in states(n, tau, 906):
        count += 1
        for k, m in enumerate(sizes):
            sites = list(range(m))
            C = np.cos(lam * G[:m])
            C[np.arange(m), np.arange(m)] = 1.0
            a = np.prod(C[:, m:], axis=1)
            p = np.clip((1 + np.abs(a)) / 2, 1e-15, 1 - 1e-15)
            total = -(p * np.log(p) + (1 - p) * np.log(1 - p)).sum()
            mean[k] += total - q.entropy(psi, sites)
            a2 = np.minimum(a ** 2, 1 - 1e-12)
            pairs[k] += pair_correction(np.tan(lam * G[:m, m:]), a2) if m > 1 else 0.0
    line_plot("f17_correction_size", sizes[1:],
              [("D, exact", (mean / count)[1:]), ("pair terms of the bound", (pairs / count)[1:])],
              "number of qubits in the union", f"total correlation $D$, n = {n}, $\\tau$ = {tau}",
              logy=True)

    series = []
    for n in NS:
        ratio = []
        for tau in TAUS:
            top, bottom = [], []
            for q, G, psi in states(n, tau, 907):
                S = blocks(q, psi, singles(3))
                P = product_entropies(G, n, tau, 3, 1)
                top.append(max(P[X] - S[X] for X in subsets(3)))
                bottom.append(triples(P, 3)[0])
            ratio.append(float(np.mean(top) / np.mean(bottom)))
        series.append((f"n = {n}", ratio))
        print("ratio", n, flush=True)
    line_plot("f18_correction_ratio", TAUS, series, "$\\tau$",
              "mean largest $D$ / mean product part of $-I_3$", logy=True, vline=1)


def long_times():
    n = NTOP
    taus = np.linspace(0.05, 8.0, 20 if SMALL else 160)
    q = Quench(n)
    G = symmetric(np.random.default_rng(908), n)
    one, tri = [], []
    for tau in taus:
        S = entropies(q, q.state(G, float(tau)), 3, 1)
        one.append(S[frozenset([0])] / log(2))
        tri.append(triples(S, 3)[0])
    fig, axes = plt.subplots(2, 1, figsize=(6.4, 5.6), sharex=True)
    axes[0].plot(taus, one)
    axes[0].set_ylabel("entropy of one qubit / log 2")
    axes[1].plot(taus, tri)
    axes[1].axhline(0, color="black", lw=0.8)
    axes[1].set_ylabel("$-I_3$ of three qubits")
    axes[1].set_xlabel(f"$\\tau$ (one draw, n = {n})")
    save("f19_long_times")


# ----------------------------------------------------------------------------- large n
def large_couplings(rng, n, m):
    G = rng.standard_normal((m, n))
    G[:, :m] = np.triu(G[:, :m], 1) + np.triu(G[:, :m], 1).T
    return G


def large_product(G, n, tau, N, size):
    """(log 2)|X| size minus the product part, from the series of log 2 - h(a)"""
    lam = (tau * log(n) / n) ** 0.5
    m = N * size
    C = np.cos(lam * G)
    C[np.arange(m), np.arange(m)] = 1.0
    logs = np.log(np.abs(C))
    total = logs.sum(axis=1)
    part = np.stack([logs[:, size * b:size * (b + 1)].sum(axis=1) for b in range(N)], axis=1)
    out = {frozenset(): 0.0}
    for X in subsets(N):
        rows = np.concatenate([np.arange(size * b, size * (b + 1)) for b in sorted(X)])
        a2 = np.exp(2 * (total[rows] - part[np.ix_(rows, sorted(X))].sum(axis=1)))
        out[X] = float((a2 / 2 + a2 ** 2 / 12 + a2 ** 3 / 30).sum())
    return out                                      # S_prod = |X| size log 2 - out[X]


def large_figures():
    tau = 2.0
    ns = [500, 1000] if SMALL else [1000, 2000, 4000, 8000, 16000]
    N = 5
    rng = np.random.default_rng(909)
    orders = {t: [] for t in (2, 3, 4, 5)}
    theory = {t: [] for t in (2, 3, 4, 5)}
    weights = {t: [] for t in (2, 3, 4, 5)}
    for n in ns:
        size = int(np.ceil(log(n) ** 2))
        G = large_couplings(rng, n, N * size)
        deficit = large_product(G, n, tau, N, size)
        S = {X: len(X) * size * log(2) - v for X, v in deficit.items()}
        J = interactions({X: -v for X, v in deficit.items()}, N)
        alpha, beta, e = graph_weights(S, J, N)
        b = tau * log(n) / n * size
        for t in orders:
            orders[t].append(float(np.mean([J[T] for T in J if len(T) == t])))
            theory[t].append(t / 2 * size * n ** -tau * b ** (t - 1))
            weights[t].append(float(min(alpha[T] for T in alpha if len(T) == t)))
        print("large", n, flush=True)
    plt.figure(figsize=(6.4, 4.2))
    for t, colour in zip(orders, plt.rcParams["axes.prop_cycle"].by_key()["color"]):
        plt.loglog(ns, orders[t], "o-", color=colour, label=f"order {t}")
        plt.loglog(ns, theory[t], "--", color=colour)
    plt.xlabel("number of qubits n")
    plt.ylabel("mean $J$ of the product part")
    plt.legend(title="dashed: (t/2) l n^-tau beta^(t-1)", fontsize=8, title_fontsize=8)
    save("f20_orders_large_n")
    line_plot("f21_weights_large_n", ns,
              [(f"order {t}", weights[t]) for t in weights], "number of qubits n",
              "smallest weight alpha of each order (product part)", logy=True, logx=True)

    n = 1000 if SMALL else 8000
    rng = np.random.default_rng(910)
    sizes = [1, 4, 16] if SMALL else [1, 2, 4, 8, 16, 32, 64, 128]
    spread, low = [], []
    G = large_couplings(rng, n, 9 * sizes[-1])
    for size in sizes:
        values = []
        for trial in range(20):
            sub = large_couplings(rng, n, 3 * size)
            deficit = large_product(sub, n, tau, 3, size)
            J = interactions({X: -v for X, v in deficit.items()}, 3)
            values.append(J[frozenset([0, 1, 2])])
        values = np.array(values)
        spread.append(float(values.std() / values.mean()))
        low.append(float(values.min() / values.mean()))
        print("spread", size, flush=True)
    line_plot("f22_concentration", sizes,
              [("standard deviation / mean", spread), ("smallest / mean", low)],
              "qubits per region", f"product part of $-I_3$ over 20 triples, n = {n}", logx=True)

    ns = [500, 1000] if SMALL else [1000, 2000, 4000, 8000, 16000]
    rng = np.random.default_rng(911)
    series = []
    for tau in (1.25, 1.5, 2.0, 3.0):
        ratio = []
        for n in ns:
            size = int(np.ceil(log(n) ** 2))
            G = large_couplings(rng, n, 3 * size)
            lam = (tau * log(n) / n) ** 0.5
            J = interactions({X: -v for X, v in large_product(G, n, tau, 3, size).items()}, 3)
            m = 3 * size
            C = np.cos(lam * G[:, m:])
            a2 = np.prod(C, axis=1) ** 2
            ratio.append(8 * pair_correction(np.tan(lam * G[:, m:]), a2) / J[frozenset([0, 1, 2])])
        series.append((f"$\\tau$ = {tau}", ratio))
        print("margin", tau, flush=True)
    line_plot("f23_margin_by_tau", ns, series, "number of qubits n",
              "8 x pair terms / product part of $-I_3$", logy=True, logx=True)


def cartoons():
    # f24: the logic of the proof
    plt.figure(figsize=(7.6, 3.4))
    ax = plt.gca()
    boxes = [(0.02, 0.62, "entropy of a union\n= sum over qubits $-$ $D$"),
             (0.37, 0.80, "sum over qubits:\nall $J_T\\geq0$"),
             (0.37, 0.40, "$D$ is at most a\nRényi-2 sum"),
             (0.72, 0.60, "$J$ of three regions\nexceeds $4^N$ max $D$"),
             (0.72, 0.12, "two stars:\nan explicit graph")]
    for x, y, text in boxes:
        ax.text(x, y, text, ha="left", va="center", fontsize=9,
                bbox=dict(boxstyle="round", fc="#e8eef6", ec="#4c78a8"))
    for a, b in [((0.27, 0.66), (0.36, 0.79)), ((0.27, 0.58), (0.36, 0.43)),
                 ((0.60, 0.79), (0.71, 0.66)), ((0.60, 0.42), (0.71, 0.55)),
                 ((0.83, 0.47), (0.83, 0.23))]:
        ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="->", color="black"))
    ax.axis("off")
    save("f24_proof_map")

    # f25: the graph for four regions from one exact state
    n = NTOP
    q = Quench(n)
    G = symmetric(np.random.default_rng(912), n)
    S = entropies(q, q.state(G, 2.0), 4, 1)
    alpha, beta, e = graph_weights(S, interactions(S, 4), 4)
    plt.figure(figsize=(6.0, 6.0))
    ax = plt.gca()
    pos = [np.array(v, float) for v in ((-1, 1), (1, 1), (1, -1), (-1, -1))]
    top = max(list(alpha.values()) + list(beta.values()))
    for T, w in list(alpha.items()) + list(beta.items()):
        if w <= 0:
            continue
        centre = sum(pos[i] for i in T) / len(T)
        if len(T) == 2 and abs(sum(pos[i] for i in T)).sum() == 0:
            centre = centre + (0.12 if 0 in T else -0.12) * np.array([1, 0])
        if len(T) == 4:
            centre = np.array([0.0, 0.0])
        for i in T:
            ax.plot([centre[0], pos[i][0]], [centre[1], pos[i][1]], color="#4c78a8",
                    lw=0.3 + 5 * w / top, alpha=0.8)
        ax.plot(*centre, "o", color="black", ms=3 + 2 * len(T))
    for i, xy in enumerate(pos):
        ax.plot(*xy, "o", ms=26, color="#d62728")
        ax.text(*xy, "ABCD"[i], color="white", ha="center", va="center")
    ax.set_title(f"stars for one state, $n={n}$, $\\tau=2$; line width grows with the weight;\n"
                 "edges to the purifier are not drawn", fontsize=9)
    ax.axis("off")
    save("f25_graph")


if __name__ == "__main__":
    if SMALL:
        import figures
        figures.OUT = os.path.join(OUT, "small")
        os.makedirs(figures.OUT, exist_ok=True)
    triple_statistics()
    two_qubit_regions()
    five_regions()
    large_regions()
    sparse_and_equal()
    correction_figures()
    long_times()
    large_figures()
    cartoons()
    with open(os.path.join(OUT, "numbers2_small.json" if SMALL else "numbers2.json"), "w") as f:
        json.dump(NUMBERS, f, indent=1)
    print("done")
