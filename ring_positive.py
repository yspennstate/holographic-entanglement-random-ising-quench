"""Coefficients of theta for rings of c copies of K5, up to c = 30, from the three eigenvalue polynomials of ring_eigen.py.
theta = 2 Z / (x (x-1)),  Z = l0^c + (x-1) l1^c + x(x-3)/2 l2^c,  checked against the transfer program for c <= 8."""
import sympy as sp
x, xi = sp.symbols("x xi")
l0 = 144 + 252 * x + 62 * x**2 + 12 * x**3 + 2 * x**4
l1 = 144 + 192 * x + 37 * x**2 + 6 * x**3 + x**4
l2 = 264 + 182 * x + 24 * x**2 + 2 * x**3
def theta(c):
    Z = sp.expand(l0**c + (x - 1) * l1**c + x * (x - 3) * l2**c / 2)
    q, r = sp.div(sp.Poly(2 * Z, x), sp.Poly(x * (x - 1), x))
    assert r.is_zero
    return q
if __name__ == "__main__":
    import sys
    sys.path.insert(0, ".")
    from weights_transfer import transfer, chain_of_k5
    for c in range(3, 8):
        t = theta(c).as_expr().subs(x, xi + 1)
        assert sp.Poly(sp.expand(t), xi).all_coeffs()[::-1] == transfer(chain_of_k5(c)), c
    print("agrees with the transfer program for c = 3..7")
    worst_xi, worst_x = None, None
    for c in range(3, 31):
        q = theta(c)
        cx = q.all_coeffs()
        cxi = sp.Poly(sp.expand(q.as_expr().subs(x, xi + 1)), xi).all_coeffs()
        mx, mxi = min(cx), min(cxi)
        worst_x = mx if worst_x is None else min(worst_x, mx)
        worst_xi = mxi if worst_xi is None else min(worst_xi, mxi)
        if c % 10 == 0 or c < 5:
            print(c, "vertices", 4 * c, "min coefficient in x:", mx, "in xi:", mxi, flush=True)
    print("overall minimum, x-basis:", worst_x, " xi-basis:", worst_xi)
