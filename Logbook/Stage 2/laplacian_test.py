"""
validate_laplacian.py  --  "verify your 3D Laplacian is correct".

Checks:
  (a) error of the FD Laplacian vs h, for 2nd- and 4th-order stencils (log-log)
  (b) the cusp: error vs r at fixed h, showing the blow-up when r <~ h
  (c) the same function works in 6D (test on a 6D Gaussian)

We compare (lap psi)/psi rather than lap psi itself, because
  * (lap psi)/psi is exactly what goes into the local energy, and
  * lap psi = (alpha^2 - 2 alpha/r) psi passes through ZERO at r = 2/alpha,
    so a relative error in lap psi would blow up there for no real reason.
"""

import numpy as np
import matplotlib.pyplot as plt
from vqmc_core import laplacian, psi_H, lap_over_psi_H_exact, radius

BLUE, ORANGE, AQUA, INK, GREY = "#257de0", "#f47230", "#00b894", "#222222", "#9c9c9c"
rng = np.random.default_rng(42)
alpha = 1.0
psi = lambda X: psi_H(X, alpha)


def random_points(n, r_min, r_max, d=3):
    """n points with random directions and radii uniform in [r_min, r_max]."""
    v = rng.standard_normal((n, d))
    v /= np.linalg.norm(v, axis=1, keepdims=True)       # unit vectors
    r = rng.uniform(r_min, r_max, n)
    return v * r[:, None]


# ---------------------------------------------------------------- (a) error vs h
R = random_points(2000, 0.5, 3.0)        # stay away from the cusp for this test
exact = lap_over_psi_H_exact(R, alpha)
hs = np.logspace(-5.5, -0.5, 41)

err = {}
for order in (2, 4):
    err[order] = np.array([
        np.median(np.abs(laplacian(psi, R, h, order) / psi(R) - exact)) for h in hs
    ])

# measured slopes in the truncation-dominated region (large-ish h)
for order, (lo, hi) in {2: (1e-3, 1e-1), 4: (2e-2, 2e-1)}.items():
    m = (hs > lo) & (hs < hi)
    slope = np.polyfit(np.log10(hs[m]), np.log10(err[order][m]), 1)[0]
    best = hs[np.argmin(err[order])]
    print(f"order {order}: fitted slope = {slope:.2f}   best h ~ {best:.1e}   "
          f"min median error = {err[order].min():.1e}")

# ---------------------------------------------------------------- (b) the cusp
r_line = np.logspace(-3, np.log10(3), 200)
R_line = np.column_stack([r_line, np.zeros_like(r_line), np.zeros_like(r_line)])  # along x-axis
exact_line = lap_over_psi_H_exact(R_line, alpha)
cusp = {}
for h in (1e-2, 1e-1):
    cusp[h] = np.abs(laplacian(psi, R_line, h, order=2) / psi(R_line) - exact_line)

# ---------------------------------------------------------------- (c) 6D check
# f = exp(-|R|^2/2) in d dimensions has lap f = (|R|^2 - d) f
d = 6
R6 = rng.standard_normal((1000, d))
f6 = lambda X: np.exp(-0.5 * np.sum(X**2, axis=1))
exact6 = (np.sum(R6**2, axis=1) - d) * f6(R6)
for order, h in ((2, 1e-4), (4, 1e-3)):
    e6 = np.max(np.abs(laplacian(f6, R6, h, order) - exact6))
    print(f"6D Gaussian check, order {order}, h={h:g}: max abs error = {e6:.1e}")

# ---------------------------------------------------------------- figure
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2))

ax1.loglog(hs, err[2], "o-", color=BLUE, lw=2, ms=4, label="2nd order (7-point)")
ax1.loglog(hs, err[4], "s-", color=ORANGE, lw=2, ms=4, label="4th order (13-point)")
# reference slopes
href = np.array([1e-3, 1e-1])
ax1.loglog(href, 0.6 * err[2][np.argmin(abs(hs - 1e-1))] * (href / 1e-1)**2, "--", color=GREY, lw=1)
ax1.text(1.2e-2, 3e-4, r"$\propto h^2$", color=INK)
href4 = np.array([1e-2, 3e-1])
ax1.loglog(href4, 0.6 * err[4][np.argmin(abs(hs - 3e-1))] * (href4 / 3e-1)**4, "--", color=GREY, lw=1)
ax1.text(1e-1, 1e-7, r"$\propto h^4$", color=INK)
ax1.text(5e-6, 3e-4, r"round-off $\propto \epsilon/h^2$", color=INK)
ax1.set_xlabel(r"step size $h$")
ax1.set_ylabel(r"median $|\nabla^2\psi/\psi - (\alpha^2 - 2\alpha/r)|$")
ax1.set_title(r"(a) FD Laplacian error, $0.5 < r < 3$, $\alpha=1$")
ax1.legend(frameon=False)
ax1.grid(alpha=0.25, which="major")

ax2.loglog(r_line, cusp[1e-2], color=BLUE, lw=2, label=r"$h = 0.01$")
ax2.loglog(r_line, cusp[1e-1], color=AQUA, lw=2, label=r"$h = 0.1$")
for h, c in ((1e-2, BLUE), (1e-1, AQUA)):
    ax2.axvline(h, color=c, ls=":", lw=1)
ax2.set_xlabel(r"distance from nucleus $r$")
ax2.set_ylabel("absolute error (2nd order)")
ax2.set_title(r"(b) Cusp at $r=0$: FD fails for $r \lesssim h$")
ax2.legend(frameon=False)
ax2.grid(alpha=0.25, which="major")

fig.tight_layout()
fig.savefig("fig_laplacian_validation.png", dpi=200)
print("saved fig_laplacian_validation.png")
