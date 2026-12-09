"""
h2_physics.py  --  Stage 3 (Tue 8 Dec afternoon): the hydrogen molecule.

Only the H2-specific physics lives here. Everything generic (Metropolis,
blocking, vmc_measure) is imported unchanged from vqmc_core.py.

Geometry: nuclei on the x-axis at q1 = (-d/2, 0, 0) and q2 = (+d/2, 0, 0).
A walker is one row of R with 6 numbers: (x1, y1, z1, x2, y2, z2).
Parameters: theta = (theta1, theta2, theta3).

Trial wavefunction (Eq. 18):
    psi = [exp(-theta1 S_A) + exp(-theta1 S_B)] * exp(-theta2 / (1 + theta3 r12))
    S_A = |r1 - q1| + |r2 - q2|     (electron 1 on nucleus 1, electron 2 on nucleus 2)
    S_B = |r1 - q2| + |r2 - q1|     (the same with the electrons swapped)

Units: Hartree atomic units.
"""

import numpy as np
from vqmc_core import vmc_measure


# ---------------------------------------------------------------------------
# 1. Geometry: all the distances we need, from a (n, 6) array of walkers
# ---------------------------------------------------------------------------
def nuclei(d):
    """Positions of the two protons, each shape (3,)."""
    q1 = np.array([-d / 2, 0.0, 0.0])
    q2 = np.array([+d / 2, 0.0, 0.0])
    return q1, q2


def distances(R, d):
    """
    Returns the four electron-nucleus distances and the electron-electron distance,
    each of shape (n,):
        r1a = |r1 - q1|, r1b = |r1 - q2|, r2a = |r2 - q1|, r2b = |r2 - q2|, r12 = |r1 - r2|
    """
    q1, q2 = nuclei(d)
    r1, r2 = R[:, 0:3], R[:, 3:6]                 # split the 6 columns into two electrons
    norm = lambda v: np.sqrt(np.sum(v**2, axis=1))
    return norm(r1 - q1), norm(r1 - q2), norm(r2 - q1), norm(r2 - q2), norm(r1 - r2)


# ---------------------------------------------------------------------------
# 2. Log of the wavefunction
# ---------------------------------------------------------------------------
def log_psi(R, theta, d):
    """
    log psi = log(e^{-t1 S_A} + e^{-t1 S_B}) - t2 / (1 + t3 r12)

    np.logaddexp(a, b) = log(e^a + e^b), computed without ever forming e^a or e^b.
    That matters: far from the nuclei, e^{-t1 S} underflows to exactly 0.0,
    and log(0) = -inf would poison the whole Metropolis run.
    """
    t1, t2, t3 = theta
    r1a, r1b, r2a, r2b, r12 = distances(R, d)
    SA = r1a + r2b
    SB = r1b + r2a
    return np.logaddexp(-t1 * SA, -t1 * SB) - t2 / (1.0 + t3 * r12)


def log_prob(R, theta, d):
    """log|psi|^2 = 2 log psi  (psi is real and positive here). This is what Metropolis needs."""
    return 2.0 * log_psi(R, theta, d)


# ---------------------------------------------------------------------------
# 3. Laplacian over psi, from log psi only
# ---------------------------------------------------------------------------
def lap_over_psi(logf, R, h=1e-3):
    """
    (lap psi)/psi with the 2nd-order stencil, using ONLY log psi.

        psi(R +/- h e_k) / psi(R) = exp( log psi(R +/- h e_k) - log psi(R) )

        (lap psi)/psi ~ (1/h^2) sum_k [ ratio_k^+ + ratio_k^- - 2 ]

    We never form psi itself, so nothing can underflow. Writing
    ratio - 1 = expm1(difference) also avoids subtracting two numbers that are
    both ~1, which would throw away digits (expm1(x) = e^x - 1, accurate for small x).

    Works in any number of dimensions (6 here): 1 + 2*6 = 13 evaluations of log psi.
    """
    R = np.atleast_2d(np.asarray(R, dtype=float))
    n, dim = R.shape
    L0 = logf(R)
    total = np.zeros(n)
    for k in range(dim):
        e = np.zeros(dim)
        e[k] = h
        total += np.expm1(logf(R + e) - L0) + np.expm1(logf(R - e) - L0)
    return total / h**2


# ---------------------------------------------------------------------------
# 4. Local energy (Eq. 17 Hamiltonian)
# ---------------------------------------------------------------------------
def potential(R, d):
    """V = -(4 electron-nucleus attractions) + 1/r12 + 1/d."""
    r1a, r1b, r2a, r2b, r12 = distances(R, d)
    return -(1 / r1a + 1 / r1b + 1 / r2a + 1 / r2b) + 1 / r12 + 1 / d


def local_energy(R, theta, d, h=1e-3):
    """E_L = -(1/2) (lap psi)/psi + V."""
    kinetic = -0.5 * lap_over_psi(lambda X: log_psi(X, theta, d), R, h)
    return kinetic + potential(R, d)


# ---------------------------------------------------------------------------
# 5. Parameter derivatives  d ln psi / d theta_k  (for Eq. 16)
# ---------------------------------------------------------------------------
def dlogpsi(R, theta, d):
    """
    One column per parameter, shape (n, 3):
        d/dt1 = -(wA S_A + wB S_B),   wA = A/(A+B), wB = 1 - wA
        d/dt2 = -1 / (1 + t3 r12)
        d/dt3 = t2 r12 / (1 + t3 r12)^2

    wA = 1 / (1 + e^{-t1 (S_B - S_A)}) is a logistic function; computing it this way
    never divides 0 by 0, even when A and B have both underflowed.
    """
    t1, t2, t3 = theta
    r1a, r1b, r2a, r2b, r12 = distances(R, d)
    SA = r1a + r2b
    SB = r1b + r2a
    wA = 0.5 * (1.0 + np.tanh(0.5 * t1 * (SB - SA)))   # = 1/(1+exp(-t1(SB-SA))), overflow-safe
    wB = 1.0 - wA
    g = 1.0 + t3 * r12
    return np.column_stack([-(wA * SA + wB * SB),
                            -1.0 / g,
                            t2 * r12 / g**2])


# ---------------------------------------------------------------------------
# 6. Convenience: one VMC measurement for H2 at fixed (theta, d)
# ---------------------------------------------------------------------------
def measure(theta, d, R0, delta, n_steps, n_burn=0, thin=1, rng=None, **kw):
    """Wraps vqmc_core.vmc_measure with the three H2 physics functions."""
    theta = np.array(theta, dtype=float)       # copy, so later updates can't change it
    return vmc_measure(
        log_prob=lambda X: log_prob(X, theta, d),
        local_energy=lambda X: local_energy(X, theta, d),
        dlogpsi=lambda X: dlogpsi(X, theta, d),
        R0=R0, delta=delta, n_steps=n_steps, n_burn=n_burn, thin=thin, rng=rng, **kw)


def initial_walkers(n, d, rng, theta1=1.0):
    """Start each electron near a different nucleus (a sensible, already-bonded guess)."""
    q1, q2 = nuclei(d)
    r1 = q1 + rng.standard_normal((n, 3)) / theta1
    r2 = q2 + rng.standard_normal((n, 3)) / theta1
    return np.hstack([r1, r2])
