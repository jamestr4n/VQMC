"""
density_xy.py  --  Fri 4 Dec, step 4: number density projected onto the x-y plane.

Sample from |psi|^2 at the optimised alpha, drop z, and make a 2D histogram of (x, y).

Check: integrating |psi|^2 over z gives the exact projected density
    n(rho) = (2 alpha^3 / pi) * rho * K1(2 alpha rho),     rho = sqrt(x^2 + y^2),
(K1 = modified Bessel function), normalised so that the integral of n over the plane is 1.
Panel (b) compares the histogram's radial profile with this curve.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.special import k1
from vqmc_core import metropolis, log_prob_H

BLUE, INK = "#257de0", "#222222"
alpha = float(np.loadtxt("alpha_opt.txt"))
rng = np.random.default_rng(11)

n_walkers = 2000
samples, acc, _ = metropolis(lambda X: log_prob_H(X, alpha),
                             rng.standard_normal((n_walkers, 3)) / alpha,
                             delta=1.0 / alpha, n_steps=20000, n_burn=500, thin=20, rng=rng)
X = samples.reshape(-1, 3)
x, y = X[:, 0], X[:, 1]                     # discard z
print(f"alpha = {alpha:.8f}, acceptance = {acc:.3f}, samples = {len(x):,}")

# ---- (a) 2D histogram, normalised to a density (counts / (N * bin area)) ----
L, nbins = 4.0, 160
H2d, xe, ye = np.histogram2d(x, y, bins=nbins, range=[[-L, L], [-L, L]], density=True)

# ---- (b) radial profile of the projected density vs the exact curve ----
rho = np.hypot(x, y)
edges = np.linspace(0, 4, 41)
counts, _ = np.histogram(rho, bins=edges)
ring_area = np.pi * (edges[1:]**2 - edges[:-1]**2)
n_mc = counts / (len(rho) * ring_area)                 # samples per unit area
n_err = np.sqrt(counts) / (len(rho) * ring_area)       # Poisson error: valid because thin=20 makes samples ~independent
rc = 0.5 * (edges[1:] + edges[:-1])
rr = np.linspace(1e-3, 4, 400)
n_exact = lambda r: 2 * alpha**3 / np.pi * r * k1(2 * alpha * r)

print(f"<rho> sampled = {rho.mean():.4f}, exact 3*pi/(8*alpha) = {3*np.pi/(8*alpha):.4f}")
chi2 = np.sum(((n_mc - n_exact(rc)) / n_err) ** 2)
print(f"radial profile: chi^2 = {chi2:.1f} for {len(rc)} bins")

fig, axs = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [1.1, 1]})

ax = axs[0]
im = ax.imshow(H2d.T, origin="lower", extent=[-L, L, -L, L], cmap="inferno",
               interpolation="nearest")
ax.set_aspect("equal")
cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
cb.set_label(r"projected density $n(x, y)$  (Bohr$^{-2}$)")
ax.set_xlabel(r"$x$ (Bohr radii)"); ax.set_ylabel(r"$y$ (Bohr radii)")
ax.set_title(rf"(a) Hydrogen ground state, $\alpha = {alpha:.4f}$")

ax = axs[1]
ax.plot(rr, n_exact(rr), color=INK, lw=1.5,
        label=r"exact $\frac{2\alpha^3}{\pi}\rho\,K_1(2\alpha\rho)$")
ax.errorbar(rc, n_mc, yerr=n_err, fmt="o", color=BLUE, ms=4, capsize=2,
            label="histogram (ring average)")
ax.set_xlabel(r"$\rho = \sqrt{x^2 + y^2}$ (Bohr radii)")
ax.set_ylabel(r"$n(\rho)$  (Bohr$^{-2}$)")
ax.set_title(r"(b) Radial profile of the projected density")
ax.legend(frameon=False)
ax.grid(alpha=0.25)

fig.tight_layout()
fig.savefig("fig_density_xy.png", dpi=200)
print("saved fig_density_xy.png")
