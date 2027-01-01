"""Symbolic check of the identities used in the paper (generic U, V, Psi).

Four-site window x = -1, 0, 1, 2 around the bond (0,1).
"""
import sympy as sp

qm, q0, q1, q2, p0, p1 = sp.symbols("qm q0 q1 q2 p0 p1")
U, V = sp.Function("U"), sp.Function("V")
Psi = sp.Function("Psi")(qm, q0, q1, q2, p0, p1)

H = (p0**2 + p1**2) / 2 + U(q0) + U(q1) + V(q0 - qm) + V(q1 - q0) + V(q2 - q1)
H0, H1 = sp.diff(H, q0), sp.diff(H, q1)
r = q1 - q0


def Vd(k):
    s = sp.Symbol("s")
    return sp.diff(V(s), s, k).subs(s, r).doit()


L0 = lambda f: p0 * sp.diff(f, q0) - H0 * sp.diff(f, p0)
L1 = lambda f: p1 * sp.diff(f, q1) - H1 * sp.diff(f, p1)
R = lambda f: p1 * sp.diff(f, p0) - p0 * sp.diff(f, p1)


def zero(e, name):
    e = sp.simplify(sp.expand(e.doit()))
    ok = e == 0
    print(("PASS " if ok else "FAIL ") + name, flush=True)
    assert ok, e


g0, g1 = L0(Psi), L1(Psi)
zero(L0(L1(Psi)) - L1(L0(Psi)) + Vd(2) * R(Psi), "[L0,L1] = -V'' R")

M = lambda f: p1 * sp.diff(f, q0) - H0 * sp.diff(f, p1)
zero(L0(R(Psi)) - R(L0(Psi)) + M(Psi), "[L0,R] = -M")
zero(p0 * M(Psi) - p1 * g0 - H0 * R(Psi), "p0 M = p1 L0 + H0 R")
M1 = lambda f: p0 * sp.diff(f, q1) - H1 * sp.diff(f, p0)
zero(L1(R(Psi)) - R(L1(Psi)) - M1(Psi), "[L1,R] = M'")
zero(p1 * M1(Psi) - p0 * g1 + H1 * R(Psi), "p1 M' = p0 L1 - H1 R")


# D_n acts on a "gradient" (a0, a1); c_n R Psi = D_n(L0 Psi, L1 Psi)
def D0(a0, a1):
    return L1(a0) - L0(a1)


def step0(D, c, n):
    def new(a0, a1):
        return (-p0 * L0(D(a0, a1)) + p0 * D(L0(a0), L1(a0))
                - c * p1 * a0 - (2 * n + 1) * H0 * D(a0, a1))
    return new


def step1(D, c, n):
    def new(a0, a1):
        return (p1 * L1(D(a0, a1)) - p1 * D(L0(a1), L1(a1))
                - c * p0 * a1 + (2 * n + 1) * H1 * D(a0, a1))
    return new


zero(Vd(2) * R(Psi) - D0(g0, g1), "c_0 = V''")
for site, p, step in ((0, p0, step0), (1, p1, step1)):
    D = D0
    for n in range(0, 2):
        c = p ** (2 * n) * Vd(n + 2)
        D = step(D, c, n)
        cn = p ** (2 * n + 2) * Vd(n + 3)
        zero(cn * R(Psi) - D(g0, g1),
             f"site {site}: p^{2*n+2} V^({n+3}) R Psi = D_{n+1}(g)")

# G_n homogeneous of degree 2n with R G_n = p1^{2n} - p0^{2n}
for n in range(1, 9):
    coeff = [sp.Integer(1)]
    for j in range(1, n):
        coeff.append(coeff[-1] * sp.Rational(2 * n - 2 * j + 1, 2 * j + 1))
    G = sum(coeff[k] * p0 ** (2 * k + 1) * p1 ** (2 * n - 2 * k - 1) for k in range(n))
    zero(R(G) - (p1 ** (2 * n) - p0 ** (2 * n)), f"R G_{n} = p1^{2*n} - p0^{2*n}")

# explicit convex test function: E[A f | q, p^2] = p1^2 - p0^2 up to sign
Hm = sp.diff(H, qm)
H2 = sp.diff(H, q2)
psi = 1 / Vd(2)
f = L1(p0 * p1 * psi) - L0(p0 * p1 * psi)
pm, p2 = sp.symbols("pm p2")
Af = (pm * sp.diff(f, qm) + p2 * sp.diff(f, q2)
      + L0(f) + L1(f))
# terms odd in pm or p2 average to zero; even part in (p0,p1) by sign average
even = sum(Af.subs({pm: 0, p2: 0, p0: s * p0, p1: t * p1}, simultaneous=True)
           for s in (1, -1) for t in (1, -1)) / 4
zero(even - (p0**2 - p1**2), "convex case: E[A f | q,p^2] = p0^2 - p1^2")
