import sys, random, time
sys.path.insert(0, __file__.replace(chr(92), "/").rsplit("/", 1)[0] or ".")
from math import comb
from weights_transfer import transfer
import weights_band as wb

def to_x(c):                      # sum c_k (x-1)^k  ->  coefficients in x
    d = len(c) - 1
    out = [0] * (d + 1)
    for k, ck in enumerate(c):
        for j in range(k + 1):
            out[j] += ck * comb(k, j) * (-1) ** (k - j)
    return out

rng = random.Random(5)
start = time.time(); n_tested = 0; worst = None; bad = None
while time.time() - start < 100:
    n = rng.randint(4, 12); w = rng.choice([2, 3])
    g = wb.random_graph(rng, n, w, rng.randint(2, 5), rng.randint(3, 8))
    if len(g) < 3 or not wb.connected(g): continue
    names = sorted({v for e in g for v in e}); r = {v: i for i, v in enumerate(names)}
    g = [(r[a], r[b]) for a, b in g]
    cx = to_x(transfer(g)); n_tested += 1
    m = min(cx)
    if worst is None or m < worst[0]: worst = (m, g, cx)
    if m < 0 and bad is None: bad = (g, cx)
print(n_tested, "graphs; smallest x-coefficient", worst[0])
if bad: print("NEGATIVE in x:", bad[0], bad[1])
