"""
validate_h2.py  --  Stage 3, Tue 8 Dec afternoon: check every H2 building block
BEFORE trusting the optimiser with it.

  (1) log psi via logaddexp  ==  log of psi computed directly (where that's possible)
  (2) 6D Laplacian vs an analytic answer (theta2 = 0: two 1s orbitals, both terms),
      error against h  -> slope 2, justifies h = 1e-3
  (3) d ln psi / d theta_k  vs finite differences in theta  (catches sign errors)
  (4) symmetries: swapping the electrons, mirroring x -> -x, rotating about the bond
  (5) Metropolis step size for the 6D walker (acceptance vs delta)
  (6) large-d limit: E -> -1 Hartree = 2 x E(H atom)

Produces fig_h2_validation.png.
"""

import numpy as np
import matplotlib.pyplot as plt
from hydrogen_functions import (log_psi, lap_over_psi, local_energy, dlogpsi, distances,
                        measure, initial_walkers)

BLUE, ORANGE, AQUA, INK, GREY = "#257de0", "#f47230", "#00b894", "#222222", "#9c9c9c"
rng = np.random.default_rng(11)
d = 1.4
theta = np.array([1.0, 0.5, 1.0])


def test_points(n, d, r_min=0.3):
    """Random 6D points, keeping every electron at least r_min from every nucleus
    (finite differences fail right at the cusps; we test the smooth region)."""
    R = initial_walkers(4 * n, d, rng)
    r1a, r1b, r2a, r2b, r12 = distances(R, d)
    ok = np.min([r1a, r1b, r2a, r2b, r12], axis=0) > r_min
    return R[ok][:n]


R = test_points(2000, d)

# ---------------------------------------------------------------- (1) logaddexp
t1, t2, t3 = theta
r1a, r1b, r2a, r2b, r12 = distances(R, d)
direct = np.log(np.exp(-t1 * (r1a + r2b)) + np.exp(-t1 * (r1b + r2a))) - t2 / (1 + t3 * r12)
print(f"(1) max |log_psi - direct log| = {np.max(abs(log_psi(R, theta, d) - direct)):.1e}")
Rfar = R + 400.0                      # move every electron ~700 Bohr away
with np.errstate(divide="ignore"):
    r = distances(Rfar, d)
    naive = np.log(np.exp(-t1 * (r[0] + r[3])) + np.exp(-t1 * (r[1] + r[2])))
print(f"    far away: naive log gives {naive[0]} (underflow), "
      f"logaddexp gives {log_psi(Rfar[:1], theta, d)[0]:.1f}")

# ---------------------------------------------------------------- (2) Laplacian vs analytic
# With theta2 = 0 there is no Jastrow factor and psi = A + B, where
#   A = e^{-t1 r1a} e^{-t1 r2b}  is a product of two 1s orbitals.
# For one 1s orbital, lap e^{-t r}/e^{-t r} = t^2 - 2t/r  (Stage 2). The two electrons'
# Laplacians add, so
#   lap A = A [2 t1^2 - 2 t1/r1a - 2 t1/r2b],   lap B = B [2 t1^2 - 2 t1/r1b - 2 t1/r2a]
#   (lap psi)/psi = wA * [...]_A + wB * [...]_B,   wA = A/(A+B)
th0 = np.array([1.0, 0.0, 1.0])
SA, SB = r1a + r2b, r1b + r2a
wA = 1.0 / (1.0 + np.exp(-th0[0] * (SB - SA)))
exact = (wA * (2 * th0[0]**2 - 2 * th0[0] / r1a - 2 * th0[0] / r2b)
         + (1 - wA) * (2 * th0[0]**2 - 2 * th0[0] / r1b - 2 * th0[0] / r2a))
lf = lambda X: log_psi(X, th0, d)
hs = np.logspace(-6, -0.7, 35)
lap_err = np.array([np.median(abs(lap_over_psi(lf, R, h) - exact)) for h in hs])
m = (hs > 3e-4) & (hs < 5e-2)
slope = np.polyfit(np.log10(hs[m]), np.log10(lap_err[m]), 1)[0]
err_1e3 = np.median(abs(lap_over_psi(lf, R, 1e-3) - exact))
print(f"(2) Laplacian: fitted slope = {slope:.2f} (expect 2);  median error at h=1e-3: {err_1e3:.1e}")

# ---------------------------------------------------------------- (3) theta derivatives
eps = 1e-6
analytic = dlogpsi(R, theta, d)
for k in range(3):
    tp, tm = theta.copy(), theta.copy()
    tp[k] += eps
    tm[k] -= eps
    fd = (log_psi(R, tp, d) - log_psi(R, tm, d)) / (2 * eps)
    print(f"(3) d ln psi / d theta{k+1}: max |analytic - finite diff| = "
          f"{np.max(abs(analytic[:, k] - fd)):.1e}")

# ---------------------------------------------------------------- (4) symmetries
R6 = R[:500]
swap = np.hstack([R6[:, 3:], R6[:, :3]])                         # electron 1 <-> 2
mirror = R6 * np.array([-1, 1, 1, -1, 1, 1])                     # x -> -x (swaps the nuclei)
c, s = np.cos(0.7), np.sin(0.7)
rot = R6.copy()                                                   # rotate about the x-axis
for j in (1, 4):
    rot[:, j], rot[:, j + 1] = c * R6[:, j] - s * R6[:, j + 1], s * R6[:, j] + c * R6[:, j + 1]
EL0 = local_energy(R6, theta, d)
for name, X in (("swap electrons", swap), ("mirror x -> -x", mirror), ("rotate about bond", rot)):
    print(f"(4) {name:18s}: max |d log psi| = {np.max(abs(log_psi(X, theta, d) - log_psi(R6, theta, d))):.1e}, "
          f"max |d E_L| = {np.max(abs(local_energy(X, theta, d) - EL0)):.1e}")

# ---------------------------------------------------------------- (5) step size
deltas = np.array([0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.3, 1.6])
acc = []
for dl in deltas:
    res = measure(theta, d, initial_walkers(300, d, rng), dl, n_steps=300, n_burn=200, rng=rng)
    acc.append(res["acc"])
acc = np.array(acc)
print("(5) acceptance:", ", ".join(f"delta={a:.1f}: {b:.2f}" for a, b in zip(deltas, acc)))

# ---------------------------------------------------------------- (6) large-d limit
# Far apart, psi -> two separate H atoms (theta1 = 1 is their exact orbital),
# so E -> 2 x (-1/2) = -1 Hartree.
big_d = [3.0, 4.0, 6.0, 8.0, 12.0]
E_big, dE_big = [], []
for D in big_d:
    res = measure(theta, D, initial_walkers(500, D, rng), 0.6,
                  n_steps=3000, n_burn=500, thin=2, rng=rng)
    E_big.append(res["E"])
    dE_big.append(res["E_err"])
    print(f"(6) d = {D:5.1f}: E = {res['E']:+.5f} +/- {res['E_err']:.5f}   (limit -1)")

# ---------------------------------------------------------------- figure
fig, axs = plt.subplots(1, 3, figsize=(14, 4.2))

ax = axs[0]
ax.loglog(hs, lap_err, "o-", color=BLUE, lw=2, ms=4, label="2nd-order, 13 evaluations")
href = np.array([3e-4, 1e-1])
ax.loglog(href, lap_err[np.argmin(abs(hs - 1e-2))] * (href / 1e-2)**2, "--", color=GREY, lw=1)
ax.text(2.5e-3, 2.5e-5, r"$\propto h^2$", color=INK)
ax.axhline(1e-3, color=ORANGE, ls=":", lw=1.5)
ax.text(1.5e-6, 1.4e-3, "typical MC error bar", color=ORANGE)
ax.axvline(1e-3, color=GREY, ls=":", lw=1)
ax.set_xlabel("$h$")
ax.set_ylabel(r"median $|\nabla^2\psi/\psi - \mathrm{exact}|$")
ax.set_title(r"(a) 6D Laplacian vs analytic ($\theta_2 = 0$)")
ax.legend(frameon=False, loc="upper center")

ax = axs[1]
ax.plot(deltas, acc, "o-", color=BLUE, lw=2)
ax.axhspan(0.3, 0.6, color=AQUA, alpha=0.15)
ax.axvline(0.6, color=GREY, ls=":", lw=1)
ax.set_xlabel(r"step size $\delta$ (Bohr)")
ax.set_ylabel("acceptance rate")
ax.set_title(r"(b) Metropolis step size, $d = 1.4$")

ax = axs[2]
ax.errorbar(big_d, E_big, yerr=dE_big, fmt="o", color=BLUE, capsize=3, label=r"VMC, $\theta=(1,\,0.5,\,1)$")
ax.axhline(-1, color=INK, lw=1.5, label="two H atoms: $-1$")
ax.set_xlabel("$d$ (Bohr)")
ax.set_ylabel(r"$\langle H\rangle$ (Hartree)")
ax.set_title("(c) Dissociation limit")
ax.legend(frameon=False)

for a in axs:
    a.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("fig_h2_validation.png", dpi=150)
print("saved fig_h2_validation.png")
