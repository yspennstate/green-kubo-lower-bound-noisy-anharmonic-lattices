"""Small test of the lower bound on a ring.

Pinned chain: U = q^2/2, V = r^2/2 + beta r^4/4, velocity flips with
-S p = gamma p (Poisson rate gamma/2 per site), temperature 1.
beta = 0 is the harmonic control, where kappa = (3 - sqrt 5)/(4 gamma') with
gamma' = 1 flip strength gamma = 1.
"""
import itertools

import numpy as np

N, M, T, gamma = 32, 4000, 1.0, 1.0
rng = np.random.default_rng(7)


def rl(a, k):          # value at site x+k
    return np.roll(a, -k, axis=1)


def run(beta, t_end=60.0, dt=0.05):
    V = lambda r: r * r / 2 + beta * r**4 / 4
    V1 = lambda r: r + beta * r**3

    # Metropolis (even/odd sweeps) for the pinned Gibbs measure
    q = rng.normal(0, 0.5, (M, N))
    parity = np.arange(N) % 2
    for sweep in range(600):
        for par in (0, 1):
            prop = q + rng.uniform(-1.2, 1.2, q.shape)
            left, right = rl(q, -1), rl(q, 1)
            dE = (prop**2 - q**2) / 2 + V(prop - left) - V(q - left) \
                + V(right - prop) - V(right - q)
            acc = (np.log(rng.random(q.shape)) < -dE / T) & (parity == par)
            q = np.where(acc, prop, q)
    p = rng.normal(0, np.sqrt(T), (M, N))

    r = rl(q, 1) - q
    d1, d2, d3 = V1(r), 1 + 3 * beta * r**2, 6 * beta * r
    d4 = 6 * beta * np.ones_like(r)
    H = q - d1 + rl(d1, -1)
    psi = 1 / d2
    psi1 = -d3 / d2**2
    psi2 = -d4 / d2**2 + 2 * d3**2 / d2**3

    def G_of(p):
        return (-psi * rl(H, 1) + rl(psi, -1) * rl(H, -1)
                + psi1 * rl(p, 1)**2 + rl(psi1 * p**2, -1))

    def AF_of(p):
        G = G_of(p)
        # derivatives of H
        Hxx = 1 + d2 + rl(d2, -1)        # dH_x/dq_x
        Hup = -d2                        # dH_x/dq_{x+1} = dH_{x+1}/dq_x
        total = -H * G
        # sum_y p_x p_y dG_x/dq_y, written term by term
        pp = p * rl(p, 1)
        pm = p * rl(p, -1)
        # -psi_x H_{x+1}: psi_x depends on q_x, q_{x+1}; H_{x+1} on q_x..q_{x+2}
        dpsi = {0: -psi1, 1: psi1}
        dHn = {0: Hup, 1: rl(Hxx, 1), 2: rl(Hup, 1)}
        for y in (0, 1, 2):
            term = -psi * dHn[y]
            if y in dpsi:
                term = term - dpsi[y] * rl(H, 1)
            total += p * rl(p, y) * term
        # psi_{x-1} H_{x-1}: H_{x-1} depends on q_{x-2..x}
        dHm = {-2: rl(Hup, -2), -1: rl(Hxx, -1), 0: rl(Hup, -1)}
        dpsm = {-1: -rl(psi1, -1), 0: rl(psi1, -1)}
        for y in (-2, -1, 0):
            term = rl(psi, -1) * dHm[y]
            if y in dpsm:
                term = term + dpsm[y] * rl(H, -1)
            total += p * rl(p, y) * term
        # psi1_x p_{x+1}^2
        total += p * p * (-psi2) * rl(p, 1)**2 + pp * psi2 * rl(p, 1)**2
        # psi1_{x-1} p_{x-1}^2
        total += pm * (-rl(psi2, -1)) * rl(p, -1)**2 + p * p * rl(psi2, -1) * rl(p, -1)**2
        # -H_y p_x dG_x/dp_y, y = x+1, x-1
        total -= rl(H, 1) * p * 2 * psi1 * rl(p, 1)
        total -= rl(H, -1) * p * 2 * rl(psi1, -1) * rl(p, -1)
        return total.sum(axis=1)

    G = G_of(p)
    a = T * np.mean(G**2)                       # |F|^2 / N
    AF = AF_of(p)
    b = np.mean(AF**2) / N
    J = -(p + rl(p, 1)) / 2 * d1
    pair = np.mean(J.sum(axis=1) * (p * G).sum(axis=1)) / N

    # pointwise check of E[AF | q, p^2] = 0 for one configuration: all sign vectors
    # on a ring this is 2^N, so average over many random sign vectors instead
    q0_AF = np.zeros(M)
    if N <= 10:                                  # exact: every sign vector
        signs = list(itertools.product([-1.0, 1.0], repeat=N))
        reps = len(signs)
        for s in signs:
            q0_AF += AF_of(np.array(s) * p)
    else:
        reps = 400
        for _ in range(reps):
            s = rng.choice([-1.0, 1.0], size=p.shape)
            q0_AF += AF_of(s * p)
    cond = np.sqrt(np.mean((q0_AF / reps)**2) / np.mean(AF**2))

    bound = T**2 / (gamma * a + b / (2 * gamma))
    bound_se = None

    # dynamics: velocity Verlet + velocity flips
    qq, pv = q.copy(), p.copy()
    force = lambda q: -q + V1(rl(q, 1) - q) - V1(q - rl(q, -1))
    f = force(qq)
    integ = np.zeros(M)
    pflip = (1 - np.exp(-gamma * dt)) / 2        # prob. of an odd number of flips
    nsteps = int(t_end / dt)
    out = []
    Jt = lambda q, p: (-(p + rl(p, 1)) / 2 * V1(rl(q, 1) - q)).sum(axis=1)
    cur = Jt(qq, pv)
    for n in range(1, nsteps + 1):
        pv = pv + dt / 2 * f
        qq = qq + dt * pv
        f = force(qq)
        pv = pv + dt / 2 * f
        pv = np.where(rng.random(pv.shape) < pflip, -pv, pv)
        new = Jt(qq, pv)
        integ += dt * (cur + new) / 2
        cur = new
        if n % (nsteps // 4) == 0:
            t = n * dt
            vals = integ**2 / (2 * T**2 * N * t)
            out.append((t, vals.mean(), vals.std() / np.sqrt(M)))

    print(f"beta={beta}")
    print(f"  a={a:.4f}  b={b:.4f}  <J,F>/N={pair:.4f} (theory T^2={T**2})")
    print(f"  |E[AF|q,p^2]|/|AF| (sign average, {reps} draws) = {cond:.4f} "
          f"(Monte Carlo zero is about {1/np.sqrt(reps):.3f})")
    print(f"  lower bound on kappa = {bound:.4f}")
    for t, m, se in out:
        print(f"  t={t:5.1f}  kappa(t)={m:.4f} +- {se:.4f}")


run(0.0)
print(f"  exact harmonic kappa = {(3 - 5**0.5) / 4 / gamma:.4f}")
run(1.0)
print("exact sign enumeration on a ring of 6:")
N = 6
run(1.0, t_end=4.0)
