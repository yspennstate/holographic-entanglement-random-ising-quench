"""Shots needed to see the sign of -I3 of three qubits after the quench.

The device runs the whole circuit, so the three measured qubits also keep the gates among
themselves and their state has non-zero correlators that contain Z. Two protocols.

  full:    the whole circuit, the 27 settings X, Y or Z on each of the three qubits.
  removed: the entropy of a region does not change if the gates inside it are left out, and the
           state without them has correlators in X and Y only. One circuit for each of the pairs
           and one for the triple, without the gates inside it (the single qubits use the whole
           circuit): 2 + 3 x 4 + 8 = 22 settings.

The same number of shots in each setting. The error of the plug-in value is found by linearising
-I3 in the measured correlators (delta method). The number printed is the shots per setting at
which the standard error is a third of |-I3|, median over coupling draws. The last lines compare
the formula with sampled measurements.
"""
from itertools import product
from math import log, sqrt

import numpy as np

import transition as T

S = np.array(list(product((1, -1), repeat=3)))              # spins, and the outcomes of a setting
P = {"I": np.eye(2), "X": np.array([[0, 1], [1, 0]]), "Y": np.array([[0, -1j], [1j, 0]]),
     "Z": np.diag([1, -1])}
WORDS = ["".join(w) for w in product("IXYZ", repeat=3)]
MATS = np.array([np.kron(np.kron(P[w[0]], P[w[1]]), P[w[2]]) for w in WORDS])
INDEX = {w: k for k, w in enumerate(WORDS)}
REGIONS = ((0,), (1,), (2,), (0, 1), (0, 2), (1, 2), (0, 1, 2))
SIGN = (-1, -1, -1, 1, 1, 1, -1)                            # -I3 = sum SIGN * S(region)


def state(G, lam, removed=()):
    """the three-qubit state; the gates inside the region `removed` are left out"""
    theta = lam / 2
    phase = np.zeros(8)
    for i in range(3):
        for k in range(i + 1, 3):
            if not (i in removed and k in removed):
                phase += G[i, k] * S[:, i] * S[:, k]
    diff = S[:, None, :] - S[None, :, :]                     # s - s'
    damp = np.prod(np.cos(theta * diff @ G[:, 3:]), axis=2)
    return np.exp(-1j * theta * (phase[:, None] - phase[None, :])) * damp / 8


def correlators(rho):
    return np.einsum("kij,ji->k", MATS, rho).real


MASKS = {r: np.array([all(c == "I" or i in r for i, c in enumerate(w)) for w in WORDS]) for r in REGIONS}


def spectrum(m, region):
    """eigenvalues and eigenvectors of (state of the region) x (maximally mixed rest)"""
    ev, vec = np.linalg.eigh(np.einsum("k,kij->ij", m * MASKS[region], MATS) / 8)
    ev = np.clip(ev, 0, None)                                # finite-shot estimates can leave the states
    return ev / ev.sum(), vec


def entropy(m, region):
    """entropy of the region from the correlators supported inside it"""
    ev = spectrum(m, region)[0]
    ev = ev[ev > 1e-300]
    return float(-(ev * np.log(ev)).sum()) - (3 - len(region)) * log(2)


def gradient(m, region):
    """derivative of the entropy in the correlators: -tr(P_w log rho) / 8 on the words of the region"""
    ev, vec = spectrum(m, region)
    logrho = (vec * np.log(np.maximum(ev, 1e-300))) @ vec.conj().T
    g = -np.einsum("kij,ji->k", MATS, logrho).real / 8 * MASKS[region]
    g[INDEX["III"]] = 0
    return g


def settings_of(letters):
    return ["".join(s) for s in product(letters, repeat=3)]


def parities(setting):
    """the words read by a setting and their value on each outcome"""
    seen = [w for w in WORDS if w != "III" and all(c in ("I", setting[i]) for i, c in enumerate(w))]
    par = np.array([[np.prod([o[i] for i, c in enumerate(w) if c != "I"]) for w in seen] for o in S])
    return seen, par


class Dataset:
    """one circuit, a list of settings, and the regions whose entropy is read from it"""

    def __init__(self, G, lam, removed, settings, regions):
        self.m = correlators(state(G, lam, removed))
        self.settings = [(s,) + parities(s) for s in settings]
        self.regions = regions
        self.used = {}
        for _, seen, _ in self.settings:
            for w in seen:
                self.used[w] = self.used.get(w, 0) + 1

    def value(self, m):
        return sum(SIGN[REGIONS.index(r)] * entropy(m, r) for r in self.regions)

    def probabilities(self, seen, par):
        p = (1 + par @ self.m[[INDEX[w] for w in seen]]) / 8
        p = np.clip(p, 0, None)
        return p / p.sum()

    def variance_per_shot(self):
        """variance of the value with one shot in each setting"""
        grad = sum(SIGN[REGIONS.index(r)] * gradient(self.m, r) for r in self.regions)
        out = 0.0
        for _, seen, par in self.settings:
            p = self.probabilities(seen, par)
            score = par @ np.array([grad[INDEX[w]] / self.used[w] for w in seen])
            out += p @ score ** 2 - (p @ score) ** 2
        return float(out)

    def sample(self, rng, shots):
        """the value from the measured frequencies"""
        total = {w: 0.0 for w in self.used}
        for _, seen, par in self.settings:
            freq = rng.multinomial(shots, self.probabilities(seen, par)) / shots
            for w, v in zip(seen, freq @ par):
                total[w] += v
        m = np.zeros(len(WORDS))
        m[INDEX["III"]] = 1
        for w, v in total.items():
            m[INDEX[w]] = v / self.used[w]
        return self.value(m)


def protocol(G, lam, name):
    if name == "full":
        return [Dataset(G, lam, (), settings_of("XYZ"), REGIONS)]
    sets = [Dataset(G, lam, (), ["XXX", "YYY"], REGIONS[:3])]
    for region in REGIONS[3:]:
        letters = ["XY" if i in region else "I" for i in range(3)]
        sets.append(Dataset(G, lam, region, ["".join(s) for s in product(*letters)], (region,)))
    return sets


def shots(G, lam, name):
    sets = protocol(G, lam, name)
    v = sum(d.value(d.m) for d in sets)
    return v, 9 * sum(d.variance_per_shot() for d in sets) / v ** 2


if __name__ == "__main__":
    # the three-qubit entropies must agree with those of transition.py
    rng = np.random.default_rng(3)
    for _ in range(5):
        G = T.draw(rng, 9)
        lam = sqrt(log(9) / 9)
        a = sum(d.value(d.m) for d in protocol(G, lam, "full"))
        b = sum(d.value(d.m) for d in protocol(G, lam, "removed"))
        assert abs(a - b) < 1e-10 and abs(a - T.minus_I3(G, lam)) < 1e-10, (a, b, T.minus_I3(G, lam))
    # closed-form gradient against a difference quotient
    d = protocol(G, lam, "full")[0]
    g = sum(s * gradient(d.m, r) for s, r in zip(SIGN, REGIONS))
    for w in ("XII", "YZI", "XXX", "ZZX"):
        e = 1e-6 * np.eye(len(WORDS))[INDEX[w]]
        assert abs((d.value(d.m + e) - d.value(d.m - e)) / 2e-6 - g[INDEX[w]]) < 1e-6, w
    print("the three computations of -I3 agree; gradient checked", flush=True)
    cases = ((8, 1.0), (20, 0.75))
    for n, tau in cases:
        rng = np.random.default_rng(3)
        lam = sqrt(tau * log(n) / n)
        draws = [T.draw(rng, n) for _ in range(200)]
        for name in ("full", "removed"):
            res = [shots(G, lam, name) for G in draws]
            v = np.array([r[0] for r in res])
            need = np.array([r[1] for r in res])
            print(f"n={n:<3} tau={tau:<5} {name:8s} share -I3>0 {np.mean(v > 0):.2f}  median |-I3| "
                  f"{np.median(np.abs(v)):.2e}  median shots per setting {np.median(need):.1e}", flush=True)
            # sampled measurements on 20 of the draws, at their own shot number
            ratio, bias = [], []
            srng = np.random.default_rng(11)
            for G, (value, want) in list(zip(draws, res))[:20]:
                sets = protocol(G, lam, name)
                got = np.array([sum(d.sample(srng, int(np.ceil(want))) for d in sets) for _ in range(200)])
                ratio.append(got.std() / (abs(value) / 3))
                bias.append((got.mean() - value) / abs(value))
            print(f"      sampled/formula standard error: median {np.median(ratio):.2f}"
                  f"   bias/|value|: median {np.median(bias):+.2f}  median of |bias| {np.median(np.abs(bias)):.2f}",
                  flush=True)
