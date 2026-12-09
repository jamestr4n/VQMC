"""
VQMC Stage 1, Day 3: Metropolis sampler for |psi_n(x)|^2 (1D harmonic oscillator, hbar=m=omega=1).
The Metropolis logic is written by hand. NumPy is used only for random numbers and array maths.
"""
import numpy as np
import matplotlib.pyplot as plt
from math import factorial, pi, sqrt

rng = np.random.default_rng(seed=42)


# ---------- Wavefunctions ----------
def hermite(n, x):
    """Physicists' Hermite polynomial H_n(x) by recurrence:
    H_{k+1} = 2x H_k - 2k H_{k-1}."""
    h_prev, h = np.ones_like(x), 2 * x
    if n == 0:
        return h_prev
    for k in range(1, n):
        h_prev, h = h, 2 * x * h - 2 * k * h_prev
    return h


def psi_unnormalised(n, x):
    """Metropolis only uses ratios, so the normalisation constant is never needed."""
    return hermite(n, x) * np.exp(-x**2 / 2)


def exact_density(n, x):
    return hermite(n, x)**2 * np.exp(-x**2) / (2**n * factorial(n) * sqrt(pi))


# ---------- Metropolis sampler ----------
def metropolis(log_prob, n_walkers, n_dims, n_steps, delta, n_burn, x0=None):
    """
    Generic Metropolis sampler. log_prob(x) returns log|psi(x)|^2 for x of shape (n_walkers, n_dims).
    The same function works for 1D, 3D (hydrogen) and 6D (H2).
    Returns samples of shape (n_steps - n_burn, n_walkers, n_dims) and the acceptance rate.
    """
    x = rng.normal(size=(n_walkers, n_dims)) if x0 is None else x0.copy()
    lp = log_prob(x)
    samples = np.empty((n_steps - n_burn, n_walkers, n_dims))
    n_accept = 0

    for step in range(n_steps):
        # 1. propose a move
        x_new = x + delta * rng.normal(size=x.shape)
        lp_new = log_prob(x_new)
        # 2. accept with probability min(1, p'/p): compare log u < log p' - log p
        accept = np.log(rng.uniform(size=n_walkers)) < (lp_new - lp)
        # 3. move the accepted walkers; the rejected ones stay where they are
        x[accept] = x_new[accept]
        lp[accept] = lp_new[accept]
        # 4. record ALL walkers after burn-in, including the ones that did not move
        if step >= n_burn:
            samples[step - n_burn] = x
            n_accept += accept.sum()

    acc_rate = n_accept / ((n_steps - n_burn) * n_walkers)
    return samples, acc_rate


def make_log_prob(n):
    # Working in logs avoids underflow far out in the tails.
    # The tiny constant avoids log(0) at the nodes of psi.
    return lambda x: np.log(psi_unnormalised(n, x[:, 0])**2 + 1e-300)


# ---------- Run and validate ----------
if __name__ == "__main__":
    n_walkers, n_steps, n_burn, delta = 500, 4000, 500, 2.0
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    xs = np.linspace(-5, 5, 400)

    print(f"{'n':>2} {'acc rate':>9} {'<x^2> MC':>10} {'exact':>6}")
    for n, ax in zip(range(4), axes.flat):
        samples, acc = metropolis(make_log_prob(n), n_walkers, 1, n_steps, delta, n_burn)
        x = samples.ravel()
        x2 = np.mean(x**2)
        print(f"{n:>2} {acc:9.3f} {x2:10.4f} {n + 0.5:6.1f}")

        ax.hist(x, bins=120, density=True, alpha=0.6, label="Metropolis samples")
        ax.plot(xs, exact_density(n, xs), "k-", lw=1.5, label=r"exact $|\psi_n|^2$")
        ax.set_title(rf"$n={n}$,  $\langle x^2\rangle={x2:.3f}$ (exact {n + 0.5})")
        ax.set_xlabel("$x$")
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("metropolis_validation.png", dpi=150)
    print("Saved metropolis_validation.png")
