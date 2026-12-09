import numpy as np
import matplotlib.pyplot as plt
from math import factorial, pi, sqrt

rng = np.random.default_rng(42)

def hermite(n, x):
    if n == 0:
        return np.ones_like(x)
    h_prev = np.ones_like(x)
    h = 2 * x
    for k in range(1, n):
        h_prev, h = h, 2*x*h - 2*k*h_prev
    return h

def psi(n, x):
    return hermite(n, x) * np.exp(-x**2 / 2)

def log_prob(n, x):
    return np.log(psi(n, x)**2 + 1e-300)

def exact_density(n, x):
    return hermite(n, x)**2 * np.exp(-x**2) / (2**n * factorial(n) * sqrt(pi))

# settings
n_walkers = 500
n_steps = 4000
n_burn = 500
delta = 2.0

fig, axes = plt.subplots(2, 2, figsize=(10, 7))
axes = axes.flatten()
xs = np.linspace(-5, 5, 400)

for n in range(4):
    # ---- Metropolis sampler (Step 5) ----
    x = rng.normal(size=n_walkers)
    lp = log_prob(n, x)
    samples = []
    n_accept = 0

    for step in range(n_steps):
        x_new = x + delta * rng.normal(size=n_walkers)
        lp_new = log_prob(n, x_new)
        accept = np.log(rng.uniform(size=n_walkers)) < lp_new - lp
        x[accept] = x_new[accept]
        lp[accept] = lp_new[accept]
        if step >= n_burn:
            samples.append(x.copy())
            n_accept += accept.sum()

    samples = np.array(samples).ravel()
    acc_rate = n_accept / ((n_steps - n_burn) * n_walkers)
    x2 = np.mean(samples**2)
    print(f"n={n}: acceptance={acc_rate:.3f}, <x^2>={x2:.4f} (exact {n + 0.5})")

    # ---- Plot ----
    ax = axes[n]
    ax.hist(samples, bins=120, density=True, alpha=0.6, label="Metropolis samples")
    ax.plot(xs, exact_density(n, xs), "k-", label="exact")
    ax.set_title(f"n = {n},  <x^2> = {x2:.3f}  (exact {n + 0.5})")
    ax.set_xlabel("x")

axes[0].legend()
plt.tight_layout()
plt.savefig("metropolis_validation.png", dpi=150)
plt.show()