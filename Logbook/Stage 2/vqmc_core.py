"""
vqmc_core.py  --  reusable machinery for Variational Quantum Monte Carlo.

Everything here works for ANY number of dimensions d.
A "configuration" is one row of an array R with shape (n_walkers, d):
    hydrogen atom : d = 3   (x, y, z of the electron)
    H2 molecule   : d = 6   (x1, y1, z1, x2, y2, z2)

Units: Hartree atomic units (hbar = m_e = e = 4*pi*eps0 = 1),
so lengths are in Bohr radii and energies in Hartree.
"""

import numpy as np


# ---------------------------------------------------------------------------
# 1. Finite-difference Laplacian in d dimensions
# ---------------------------------------------------------------------------
def laplacian(f, R, h, order=2):
    """
    Finite-difference Laplacian of a scalar function f at many points.

    Parameters
    ----------
    f     : callable, f(R) -> array of shape (n,)   (one value per row of R)
    R     : array of shape (n, d)                    (n points in d dimensions)
    h     : step size
    order : 2 -> 3-point stencil per axis  (the "7-point" stencil in 3D), error O(h^2)
            4 -> 5-point stencil per axis  (the "13-point" stencil in 3D), error O(h^4)

    Idea: the Laplacian is a sum of second derivatives, one per axis,
        lap f = d2f/dx1^2 + d2f/dx2^2 + ... + d2f/dxd^2,
    so take the 1D stencil from Stage 1 along each axis and add them up.
    """
    R = np.atleast_2d(np.asarray(R, dtype=float))
    n, d = R.shape
    f0 = f(R)                      # f at the centre point, reused for every axis
    total = np.zeros_like(f0)

    for i in range(d):             # loop over the columns (axes) of R
        e = np.zeros(d)
        e[i] = h                   # step of size h along axis i only

        if order == 2:
            # f'' ~ [f(x+h) - 2 f(x) + f(x-h)] / h^2
            total += f(R + e) - 2.0 * f0 + f(R - e)
        elif order == 4:
            # f'' ~ [-f(x+2h) + 16 f(x+h) - 30 f(x) + 16 f(x-h) - f(x-2h)] / (12 h^2)
            total += (-f(R + 2 * e) + 16.0 * f(R + e) - 30.0 * f0
                      + 16.0 * f(R - e) - f(R - 2 * e)) / 12.0
        else:
            raise ValueError("order must be 2 or 4")

    return total / h**2


# ---------------------------------------------------------------------------
# 2. Metropolis sampler for many walkers in d dimensions
# ---------------------------------------------------------------------------
def metropolis(log_prob, R0, delta, n_steps, n_burn=0, thin=1, rng=None):
    """
    Sample from P(R) proportional to exp(log_prob(R)) with the Metropolis algorithm.

    Parameters
    ----------
    log_prob : callable, log_prob(R) -> shape (n_walkers,)
               log of the UNNORMALISED target density, e.g. log|psi|^2.
    R0       : starting positions, shape (n_walkers, d)
    delta    : proposal step size (std of the Gaussian step in every direction)
    n_steps  : number of steps to KEEP (after burn-in)
    n_burn   : number of initial steps to throw away (equilibration)
    thin     : keep every `thin`-th step (reduces correlation and memory)
    rng      : numpy Generator (pass one in for reproducibility)

    Returns
    -------
    samples  : array (n_kept, n_walkers, d)
    acc_rate : fraction of proposals accepted (post burn-in)
    R        : final walker positions (use these to warm-start the next run)
    """
    rng = np.random.default_rng() if rng is None else rng
    R = np.array(R0, dtype=float, copy=True)
    n_walkers, d = R.shape
    lp = log_prob(R)                       # current log-probability of every walker

    samples = []
    n_accepted = 0
    n_proposed = 0

    for step in range(n_burn + n_steps):
        # 1. propose: Gaussian step in all d directions at once
        R_new = R + delta * rng.standard_normal((n_walkers, d))
        lp_new = log_prob(R_new)

        # 2. accept with probability min(1, P_new / P_old).
        #    In logs: accept if log(u) < log P_new - log P_old,  u ~ Uniform(0,1).
        #    Differences of logs never overflow, unlike ratios of exponentials.
        accept = np.log(rng.random(n_walkers)) < (lp_new - lp)

        # 3. move the accepted walkers; rejected ones stay where they are
        R[accept] = R_new[accept]
        lp[accept] = lp_new[accept]

        if step >= n_burn:
            n_accepted += accept.sum()
            n_proposed += n_walkers
            if (step - n_burn) % thin == 0:
                samples.append(R.copy())

    return np.array(samples), n_accepted / n_proposed, R


# ---------------------------------------------------------------------------
# 3. Hydrogen-atom physics: trial wavefunction psi = exp(-alpha r)
# ---------------------------------------------------------------------------
def radius(R):
    """Distance from the origin (the proton) for each row of R."""
    return np.sqrt(np.sum(R**2, axis=1))


def psi_H(R, alpha):
    return np.exp(-alpha * radius(R))


def log_prob_H(R, alpha):
    """log|psi|^2 = -2 alpha r   (no normalisation needed for Metropolis)."""
    return -2.0 * alpha * radius(R)


def lap_over_psi_H_exact(R, alpha):
    """Analytic  (lap psi)/psi = alpha^2 - 2 alpha / r."""
    r = radius(R)
    return alpha**2 - 2.0 * alpha / r


def local_energy_H(R, alpha, h=1e-3, order=4):
    """
    Local energy E_L = -(1/2) (lap psi)/psi - 1/r, with the Laplacian done numerically.
    (Used on Friday.)  Exact answer for checking: -alpha^2/2 + (alpha - 1)/r.
    """
    psi = lambda X: psi_H(X, alpha)
    kinetic = -0.5 * laplacian(psi, R, h, order) / psi(R)
    return kinetic - 1.0 / radius(R)


# ---------------------------------------------------------------------------
# 4. Analytic distributions for validating the sampler
# ---------------------------------------------------------------------------
def P_r_exact(r, alpha):
    """Radial PDF: P(r) = 4 alpha^3 r^2 exp(-2 alpha r)."""
    return 4.0 * alpha**3 * r**2 * np.exp(-2.0 * alpha * r)


def p_x_exact(x, alpha):
    """Marginal PDF of one Cartesian coordinate: (alpha/2)(1 + 2 alpha |x|) exp(-2 alpha |x|)."""
    ax = np.abs(x)
    return 0.5 * alpha * (1.0 + 2.0 * alpha * ax) * np.exp(-2.0 * alpha * ax)
"""
vqmc_core.py  --  reusable machinery for Variational Quantum Monte Carlo.

Everything here works for ANY number of dimensions d.
A "configuration" is one row of an array R with shape (n_walkers, d):
    hydrogen atom : d = 3   (x, y, z of the electron)
    H2 molecule   : d = 6   (x1, y1, z1, x2, y2, z2)

Units: Hartree atomic units (hbar = m_e = e = 4*pi*eps0 = 1),
so lengths are in Bohr radii and energies in Hartree.
"""

import numpy as np


# ---------------------------------------------------------------------------
# 1. Finite-difference Laplacian in d dimensions
# ---------------------------------------------------------------------------
def laplacian(f, R, h, order=2):
    """
    Finite-difference Laplacian of a scalar function f at many points.

    Parameters
    ----------
    f     : callable, f(R) -> array of shape (n,)   (one value per row of R)
    R     : array of shape (n, d)                    (n points in d dimensions)
    h     : step size
    order : 2 -> 3-point stencil per axis  (the "7-point" stencil in 3D), error O(h^2)
            4 -> 5-point stencil per axis  (the "13-point" stencil in 3D), error O(h^4)

    Idea: the Laplacian is a sum of second derivatives, one per axis,
        lap f = d2f/dx1^2 + d2f/dx2^2 + ... + d2f/dxd^2,
    so take the 1D stencil from Stage 1 along each axis and add them up.
    """
    R = np.atleast_2d(np.asarray(R, dtype=float))
    n, d = R.shape
    f0 = f(R)                      # f at the centre point, reused for every axis
    total = np.zeros_like(f0)

    for i in range(d):             # loop over the columns (axes) of R
        e = np.zeros(d)
        e[i] = h                   # step of size h along axis i only

        if order == 2:
            # f'' ~ [f(x+h) - 2 f(x) + f(x-h)] / h^2
            total += f(R + e) - 2.0 * f0 + f(R - e)
        elif order == 4:
            # f'' ~ [-f(x+2h) + 16 f(x+h) - 30 f(x) + 16 f(x-h) - f(x-2h)] / (12 h^2)
            total += (-f(R + 2 * e) + 16.0 * f(R + e) - 30.0 * f0
                      + 16.0 * f(R - e) - f(R - 2 * e)) / 12.0
        else:
            raise ValueError("order must be 2 or 4")

    return total / h**2


# ---------------------------------------------------------------------------
# 2. Metropolis sampler for many walkers in d dimensions
# ---------------------------------------------------------------------------
def metropolis(log_prob, R0, delta, n_steps, n_burn=0, thin=1, rng=None):
    """
    Sample from P(R) proportional to exp(log_prob(R)) with the Metropolis algorithm.

    Parameters
    ----------
    log_prob : callable, log_prob(R) -> shape (n_walkers,)
               log of the UNNORMALISED target density, e.g. log|psi|^2.
    R0       : starting positions, shape (n_walkers, d)
    delta    : proposal step size (std of the Gaussian step in every direction)
    n_steps  : number of steps to KEEP (after burn-in)
    n_burn   : number of initial steps to throw away (equilibration)
    thin     : keep every `thin`-th step (reduces correlation and memory)
    rng      : numpy Generator (pass one in for reproducibility)

    Returns
    -------
    samples  : array (n_kept, n_walkers, d)
    acc_rate : fraction of proposals accepted (post burn-in)
    R        : final walker positions (use these to warm-start the next run)
    """
    rng = np.random.default_rng() if rng is None else rng
    R = np.array(R0, dtype=float, copy=True)
    n_walkers, d = R.shape
    lp = log_prob(R)                       # current log-probability of every walker

    samples = []
    n_accepted = 0
    n_proposed = 0

    for step in range(n_burn + n_steps):
        # 1. propose: Gaussian step in all d directions at once
        R_new = R + delta * rng.standard_normal((n_walkers, d))
        lp_new = log_prob(R_new)

        # 2. accept with probability min(1, P_new / P_old).
        #    In logs: accept if log(u) < log P_new - log P_old,  u ~ Uniform(0,1).
        #    Differences of logs never overflow, unlike ratios of exponentials.
        accept = np.log(rng.random(n_walkers)) < (lp_new - lp)

        # 3. move the accepted walkers; rejected ones stay where they are
        R[accept] = R_new[accept]
        lp[accept] = lp_new[accept]

        if step >= n_burn:
            n_accepted += accept.sum()
            n_proposed += n_walkers
            if (step - n_burn) % thin == 0:
                samples.append(R.copy())

    return np.array(samples), n_accepted / n_proposed, R


# ---------------------------------------------------------------------------
# 3. Hydrogen-atom physics: trial wavefunction psi = exp(-alpha r)
# ---------------------------------------------------------------------------
def radius(R):
    """Distance from the origin (the proton) for each row of R."""
    return np.sqrt(np.sum(R**2, axis=1))


def psi_H(R, alpha):
    return np.exp(-alpha * radius(R))


def log_prob_H(R, alpha):
    """log|psi|^2 = -2 alpha r   (no normalisation needed for Metropolis)."""
    return -2.0 * alpha * radius(R)


def lap_over_psi_H_exact(R, alpha):
    """Analytic  (lap psi)/psi = alpha^2 - 2 alpha / r."""
    r = radius(R)
    return alpha**2 - 2.0 * alpha / r


def local_energy_H(R, alpha, h=1e-3, order=4):
    """
    Local energy E_L = -(1/2) (lap psi)/psi - 1/r, with the Laplacian done numerically.
    (Used on Friday.)  Exact answer for checking: -alpha^2/2 + (alpha - 1)/r.
    """
    psi = lambda X: psi_H(X, alpha)
    kinetic = -0.5 * laplacian(psi, R, h, order) / psi(R)
    return kinetic - 1.0 / radius(R)


# ---------------------------------------------------------------------------
# 4. Analytic distributions for validating the sampler
# ---------------------------------------------------------------------------
def P_r_exact(r, alpha):
    """Radial PDF: P(r) = 4 alpha^3 r^2 exp(-2 alpha r)."""
    return 4.0 * alpha**3 * r**2 * np.exp(-2.0 * alpha * r)


def p_x_exact(x, alpha):
    """Marginal PDF of one Cartesian coordinate: (alpha/2)(1 + 2 alpha |x|) exp(-2 alpha |x|)."""
    ax = np.abs(x)
    return 0.5 * alpha * (1.0 + 2.0 * alpha * ax) * np.exp(-2.0 * alpha * ax)
