"""Figures and numbers for the note on holographic inequalities after a random Ising quench.

    python figures.py            all figures into figures/ and numbers into figures/numbers.json

Exact states are built for n <= 16 qubits. For large n only the couplings leaving the regions
are drawn, and the product part and the pair correction are evaluated from them.
"""
from itertools import combinations
from math import log
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(OUT, exist_ok=True)
NUMBERS = {}


# ----------------------------------------------------------------------------- exact states
class Quench:
    def __init__(self, n):
        self.n = n
        self.x = 1 - 2 * ((np.arange(1 << n)[:, None] >> np.arange(n)) & 1).astype(np.float64)

    def state(self, G, tau):
        n = self.n
        lam = (tau * log(n) / n) ** 0.5
        phase = np.einsum("bi,bi->b", self.x @ np.triu(G, 1), self.x)
        return (np.exp(-0.5j * lam * phase) / 2 ** (n / 2)).astype(np.complex64)

    def entropy(self, psi, sites):
        n = self.n
        rest = [i for i in range(n) if i not in sites]
        t = psi.reshape((2,) * n).transpose([n - 1 - i for i in list(sites) + rest])
        t = t.reshape(1 << len(sites), -1)
        p = np.linalg.eigvalsh(t @ t.conj().T).astype(np.float64)
        p = p[p > 1e-9]
        p /= p.sum()
        return float(-(p * np.log(p)).sum())


def subsets(N, least=1):
    return [frozenset(c) for k in range(least, N + 1) for c in combinations(range(N), k)]


def entropies(q, psi, N, size):
    out = {frozenset(): 0.0}
    for X in subsets(N):
        sites = [size * b + k for b in sorted(X) for k in range(size)]
        out[X] = q.entropy(psi, sites)
    return out


def interactions(S, N):
    """J_T of the criterion: S_X = sum_i S_i - sum_{T in X, |T|>=2} J_T."""
    J = {}
    for T in subsets(N, 2):
        value = sum(S[frozenset([i])] for i in T) - S[T]
        value -= sum(J[U] for U in subsets(N, 2) if U < T)
        J[T] = value
    return J


def graph_weights(S, J, N):
    """alpha, beta, e of the union of stars in the proof of the criterion."""
    alpha, beta = {}, {}
    for T in sorted(subsets(N, 2), key=len, reverse=True):
        above = sum(beta.get(T | {j}, 0.0) for j in range(N) if j not in T)
        if len(T) >= 4:
            beta[T] = max(0.0, above - J[T]) / (len(T) - 3)
        alpha[T] = J[T] + (len(T) - 3) * beta.get(T, 0.0) - above
    e = [S[frozenset([i])] - sum(alpha[T] + beta.get(T, 0.0) for T in alpha if i in T)
         for i in range(N)]
    return alpha, beta, e


def cut_values(alpha, beta, e, N):
    """Minimal cuts of the union of stars: each star is cut on its own."""
    out = {}
    for X in subsets(N):
        value = sum(e[i] for i in X)
        for family, shift in ((alpha, 1), (beta, 3)):
            for T, w in family.items():
                k = len(T & X)
                value += w * min(k, len(T) - k + len(T) - shift)
        out[X] = value
    return out


def mmi_margin(S, N):
    """Smallest -I3 over all triples of disjoint composite parties, purifier included."""
    parties = range(N + 1)

    def ent(X):
        return S[frozenset(range(N)) - X] if N in X else S[frozenset(X)]

    worst = np.inf
    for labels in np.ndindex(*(4,) * (N + 1)):
        A, B, C = (frozenset(p for p in parties if labels[p] == k) for k in (1, 2, 3))
        if not (A and B and C) or not (min(A) < min(B) < min(C)):
            continue
        value = ent(A | B) + ent(A | C) + ent(B | C) - ent(A) - ent(B) - ent(C) - ent(A | B | C)
        worst = min(worst, value)
    return worst


def product_entropies(G, n, tau, N, size):
    """sum_i h(a_i^X) for every union X."""
    lam = (tau * log(n) / n) ** 0.5
    m = N * size
    C = np.cos(lam * G[:m])
    C[np.arange(m), np.arange(m)] = 1.0
    out = {frozenset(): 0.0}
    for X in subsets(N):
        sites = [size * b + k for b in sorted(X) for k in range(size)]
        inside = np.zeros(C.shape[1], bool)
        inside[sites] = True
        a = np.abs(np.prod(C[np.ix_(sites, np.flatnonzero(~inside))], axis=1))
        p = np.clip((1 + a) / 2, 1e-15, 1 - 1e-15)
        out[X] = float(-(p * np.log(p) + (1 - p) * np.log(1 - p)).sum())
    return out


def symmetric(rng, n):
    G = np.triu(rng.standard_normal((n, n)), 1)
    return G + G.T


def save(name):
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, name + ".png"), dpi=170)
    plt.close()
    print(name, flush=True)


# ----------------------------------------------------------------------------- figures
def fig_stars():
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
    cases = [(3, r"weight $k-1=2$", r"$J=1$ on all three"),
             (4, r"weight $k-1=3$", r"$J=1$ on all four"),
             (4, r"weight $k-3=1$", r"$J=-1$ on all four, $+1$ on each three")]
    for ax, (k, weight, text) in zip(axes, cases):
        for i in range(k):
            ang = np.pi * (0.15 + 0.7 * i / (k - 1))
            x, y = np.cos(ang), np.sin(ang)
            ax.plot([0, x], [0, y], "k-", lw=1.5)
            ax.plot(x, y, "o", ms=20, color="#4c78a8")
            ax.text(x, y, "ABCD"[i], color="white", ha="center", va="center")
            ax.text(0.55 * x + 0.04, 0.55 * y, "1", fontsize=9)
        ax.plot([0, 0], [0, -0.8], color="#d62728", lw=2.5)
        ax.plot(0, -0.8, "s", ms=18, color="#d62728")
        ax.text(0, -0.8, "O", color="white", ha="center", va="center")
        ax.text(0.08, -0.4, weight, fontsize=9, color="#d62728")
        ax.plot(0, 0, "o", ms=7, color="black")
        ax.set_title(text, fontsize=10)
        ax.set_xlim(-1.2, 1.2)
        ax.set_ylim(-1.05, 1.15)
        ax.axis("off")
    save("f01_stars")


def exact_sweep(taus, sizes, N, size, draws, seed):
    """For each n and tau: exact entropies of all unions over several coupling draws."""
    out = {}
    for n in sizes:
        q = Quench(n)
        rng = np.random.default_rng(seed + n)
        couplings = [symmetric(rng, n) for _ in range(draws)]
        for tau in taus:
            rows = []
            for G in couplings:
                S = entropies(q, q.state(G, tau), N, size)
                P = product_entropies(G, n, tau, N, size)
                rows.append((S, P))
            out[n, tau] = rows
            print("exact", n, tau, flush=True)
    return out


def exact_figures():
    N, draws = 4, 24
    taus = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0]
    sizes = [8, 10, 12, 14]
    data = exact_sweep(taus, sizes, N, 1, draws, 500)
    R = frozenset([0, 1, 2])
    stats = {}
    for key, rows in data.items():
        J3, J3p, inside, crit, D = [], [], [], [], []
        for S, P in rows:
            J = interactions(S, N)
            J3.append(np.mean([J[T] for T in J if len(T) == 3]))
            JP = interactions(P, N)
            J3p.append(np.mean([JP[T] for T in JP if len(T) == 3]))
            inside.append(mmi_margin(S, N) >= -2e-6)
            alpha, beta, e = graph_weights(S, J, N)
            crit.append(min(alpha.values()) >= -2e-6 and min(e) >= 0)
            D.append(P[frozenset(range(N))] - S[frozenset(range(N))])
            if crit[-1]:
                cut = cut_values(alpha, beta, e, N)
                assert max(abs(cut[X] - S[X]) for X in cut) < 1e-9
        stats[key] = dict(J3=float(np.mean(J3)), J3se=float(np.std(J3) / draws ** 0.5),
                          J3p=float(np.mean(J3p)), inside=float(np.mean(inside)),
                          crit=float(np.mean(crit)), D=float(np.mean(D)))
    NUMBERS["exact_four_single_qubits"] = {f"n={n} tau={t}": v for (n, t), v in stats.items()}

    for name, field, label in (("f02_inside_cone", "inside", "share of draws inside the cone"),
                               ("f03_criterion", "crit",
                                r"share of draws with all graph weights $\geq0$")):
        plt.figure(figsize=(6.4, 4.2))
        for n in sizes:
            plt.plot(taus, [stats[n, t][field] for t in taus], "o-", label=f"$n={n}$")
        plt.axvline(1, color="gray", ls=":")
        plt.xlabel(r"$\tau$")
        plt.ylabel(label)
        plt.ylim(-0.03, 1.03)
        plt.legend()
        save(name)

    plt.figure(figsize=(6.4, 4.2))
    for n, colour in zip(sizes, plt.rcParams["axes.prop_cycle"].by_key()["color"]):
        plt.errorbar(taus, [stats[n, t]["J3"] for t in taus],
                     [stats[n, t]["J3se"] for t in taus], fmt="o-", color=colour, label=f"$n={n}$")
        plt.plot(taus, [stats[n, t]["J3p"] for t in taus], "--", color=colour)
    plt.yscale("log")
    plt.xlabel(r"$\tau$")
    plt.ylabel(r"mean $-I_3$ of three qubits")
    plt.legend(title="solid: exact, dashed: product part", fontsize=8,
               title_fontsize=8, loc="center left", bbox_to_anchor=(1.0, 0.5))
    save("f04_tripartite_vs_tau")

    plt.figure(figsize=(6.4, 4.2))
    for tau in (0.5, 1.0, 2.0):
        for order, marker in ((2, "o"), (3, "s"), (4, "^")):
            values = []
            for n in sizes:
                v = []
                for S, _ in data[n, tau]:
                    J = interactions(S, N)
                    v.append(np.mean([abs(J[T]) for T in J if len(T) == order]))
                values.append(np.mean(v))
            plt.plot(sizes, values, marker + "-",
                     color={0.5: "#1f77b4", 1.0: "#ff7f0e", 2.0: "#2ca02c"}[tau],
                     label=rf"$\tau={tau}$, $|T|={order}$")
    plt.yscale("log")
    plt.xlabel("number of qubits n")
    plt.ylabel(r"mean $|J_T|$, regions of one qubit")
    plt.legend(fontsize=9, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.16))
    save("f05_orders")

    S, P = data[14, 1.5][0]
    J = interactions(S, N)
    alpha, beta, e = graph_weights(S, J, N)
    labels, values = [], []
    for T in sorted(alpha, key=lambda t: (len(t), sorted(t))):
        labels.append(r"$\alpha_{%s}$" % "".join("ABCD"[i] for i in sorted(T)))
        values.append(alpha[T])
    for T in beta:
        labels.append(r"$\beta_{%s}$" % "".join("ABCD"[i] for i in sorted(T)))
        values.append(beta[T])
    plt.figure(figsize=(7.6, 3.8))
    plt.bar(range(len(values)), values, color="#4c78a8")
    plt.xticks(range(len(values)), labels, rotation=60, fontsize=8)
    plt.yscale("symlog", linthresh=1e-4)
    plt.ylabel("weight of the star")
    plt.title(r"one draw, $n=14$, $\tau=1.5$; purifier edges $e_i$ = "
              + ", ".join(f"{v:.3f}" for v in e), fontsize=8)
    save("f06_weights")


def pair_correction(T, a2):
    """Pair terms of the bound on D: sum over i<i' of the two components, with p = tan tan."""
    first = T @ T.T
    second = (T ** 2) @ (T ** 2).T
    even = np.exp(-second / 2)
    odd = first + (T ** 3) @ (T ** 3).T / 3
    ss = even * np.sinh(odd)
    cc = even * np.cosh(odd) - 1
    w = np.outer(a2 / (1 - a2), a2 / (1 - a2))
    total = w * (ss ** 2 + cc ** 2)
    np.fill_diagonal(total, 0)
    return float(total.sum() / 2)


def large_figures():
    tau, N = 2.0, 3
    ns = [1000, 2000, 4000, 8000, 16000, 32000]
    rows = []
    rng = np.random.default_rng(7)
    for n in ns:
        size = int(np.ceil(log(n) ** 2))
        m = N * size
        lam = (tau * log(n) / n) ** 0.5
        G = rng.standard_normal((m, n))
        G[:, :m] = (np.triu(G[:, :m], 1) + np.triu(G[:, :m], 1).T)
        C = np.cos(lam * G)
        C[np.arange(m), np.arange(m)] = 1.0
        P = {frozenset(): 0.0}
        for X in subsets(N):
            sites = [size * b + k for b in sorted(X) for k in range(size)]
            inside = np.zeros(n, bool)
            inside[sites] = True
            a2 = np.prod(C[np.ix_(sites, np.flatnonzero(~inside))], axis=1) ** 2
            # log 2 - h(a) from its series; h itself would lose the digits that matter here
            P[X] = -float((a2 / 2 + a2 ** 2 / 12 + a2 ** 3 / 30).sum()) + len(sites) * log(2)
        deficit = {X: len(X) * size * log(2) - P[X] for X in P}
        J3 = interactions({X: -deficit[X] for X in deficit}, N)[frozenset(range(N))]
        a2 = np.prod(C[:, m:], axis=1) ** 2
        D = pair_correction(np.tan(lam * G[:, m:]), a2)
        beta = lam ** 2 * size
        rows.append(dict(n=n, size=size, J3=J3, leading=1.5 * size * n ** -tau * beta ** 2, D=D))
        print(rows[-1], flush=True)
    NUMBERS["large_n_tau_2"] = rows

    plt.figure(figsize=(6.4, 4.2))
    plt.loglog(ns, [r["J3"] for r in rows], "o-", label=r"product part of $-I_3$")
    plt.loglog(ns, [r["leading"] for r in rows], "k--", label=r"$\frac{3}{2}\,\ell\,n^{-\tau}\beta^2$")
    plt.loglog(ns, [r["D"] for r in rows], "s-", label=r"pair terms of the bound on $D$")
    plt.xlabel("number of qubits n")
    plt.ylabel("entropy (nats)")
    plt.legend()
    save("f07_large_n")

    plt.figure(figsize=(6.4, 4.2))
    plt.loglog(ns, [8 * r["D"] / r["J3"] for r in rows], "o-")
    plt.axhline(1, color="gray", ls=":")
    plt.xlabel("number of qubits n")
    plt.ylabel(r"$8D$ (pair terms) / product part of $-I_3$")
    save("f08_ratio")


if __name__ == "__main__":
    fig_stars()
    exact_figures()
    large_figures()
    with open(os.path.join(OUT, "numbers.json"), "w") as f:
        json.dump(NUMBERS, f, indent=1)
    print("done")
