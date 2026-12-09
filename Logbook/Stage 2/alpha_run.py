"""
scan_alpha.py  --  Fri 4 Dec, step 1: scan alpha from 0.5 to 1.5.

For each alpha, one VMC run measures
  <H>(alpha)       vs analytic  alpha^2/2 - alpha
  Var(E_L)(alpha)  vs analytic  alpha^2 (alpha - 1)^2
  d<H>/d alpha     vs analytic  alpha - 1     (checks Eq. 16 before we optimise with it)
all with blocking error bars.

One figure shows that the energy estimator, the sampler, the gradient formula
and the variational principle all work.
"""

import numpy as np
import matplotlib.pyplot as plt
from vqmc_core import vmc_measure, log_prob_H, local_energy_H, dlogpsi_H

BLUE, ORANGE, INK, GREY = "#257de0", "#f47230", "#222222", "#9c9c9c"
rng = np.random.default_rng(4)

alphas = np.linspace(0.5, 1.5, 21)
n_walkers, n_steps, n_burn, thin = 500, 4000, 500, 2

rows = []
R = rng.standard_normal((n_walkers, 3)) / alphas[0]
for a in alphas:
    res = vmc_measure(
        log_prob=lambda X: log_prob_H(X, a),
        local_energy=lambda X: local_energy_H(X, a),
        dlogpsi=lambda X: dlogpsi_H(X, a),
        R0=R, delta=1.0 / a,                 # step size scales with the width 1/alpha
        n_steps=n_steps, n_burn=n_burn, thin=thin, rng=rng)
    R = res["R"]                             # warm start the next alpha
    rows.append((a, res["E"], res["E_err"], res["var"], res["var_err"],
                 res["grad"][0], res["grad_err"][0], res["acc"]))

rows = np.array(rows)
a, E, dE, V, dV, G, dG, acc = rows.T
np.savetxt("scan_alpha_results.txt", rows, header="alpha E E_err var var_err grad grad_err acc")

# ---- printed table, with pulls = (MC - exact)/error ----
E_ex, V_ex, G_ex = a**2 / 2 - a, a**2 * (a - 1) ** 2, a - 1
print(" alpha |      <H> +/- err       | exact <H> | pull |  Var(E_L)  | exact Var |  grad   | exact | acc")
for i in range(len(a)):
    pull = (E[i] - E_ex[i]) / dE[i] if dE[i] > 1e-12 else 0.0
    print(f" {a[i]:.2f}  | {E[i]:+.6f} +/- {dE[i]:.1e} | {E_ex[i]:+.6f} | {pull:+.1f} | "
          f"{V[i]:.3e} | {V_ex[i]:.3e} | {G[i]:+.4f} | {G_ex[i]:+.3f} | {acc[i]:.2f}")

ok = dE > 1e-10
pulls = (E[ok] - E_ex[ok]) / dE[ok]
print(f"\nEnergy pulls (excluding alpha=1): mean {pulls.mean():+.2f}, std {pulls.std():.2f} "
      f"(correct error bars give mean ~0, std ~1)")
i1 = np.argmin(abs(a - 1))
print(f"At alpha = 1: <H> = {E[i1]:.12f} +/- {dE[i1]:.1e},  Var(E_L) = {V[i1]:.1e}")

# ---- figure ----
aa = np.linspace(0.45, 1.55, 300)
fig, axs = plt.subplots(1, 3, figsize=(13, 4))

ax = axs[0]
ax.plot(aa, aa**2 / 2 - aa, color=INK, lw=1.5, label=r"exact $\frac{\alpha^2}{2}-\alpha$")
ax.errorbar(a, E, yerr=dE, fmt="o", color=BLUE, ms=5, capsize=2, label="VMC")
ax.axvline(1, color=GREY, ls=":", lw=1)
ax.set_xlabel(r"$\alpha$"); ax.set_ylabel(r"$\langle H\rangle$ (Hartree)")
ax.set_title(r"(a) Energy: minimum $-\frac{1}{2}$ at $\alpha = 1$")
ax.legend(frameon=False)

ax = axs[1]
ax.plot(aa, aa**2 * (aa - 1) ** 2, color=INK, lw=1.5, label=r"exact $\alpha^2(\alpha-1)^2$")
ax.errorbar(a, V, yerr=dV, fmt="o", color=ORANGE, ms=5, capsize=2, label="VMC")
ax.axvline(1, color=GREY, ls=":", lw=1)
ax.set_xlabel(r"$\alpha$"); ax.set_ylabel(r"$\mathrm{Var}(E_L)$ (Hartree$^2$)")
ax.set_title(r"(b) Zero variance at $\alpha = 1$")
ax.legend(frameon=False)

ax = axs[2]
ax.plot(aa, aa - 1, color=INK, lw=1.5, label=r"exact $\alpha - 1$")
ax.errorbar(a, G, yerr=dG, fmt="o", color=BLUE, ms=5, capsize=2, label="Eq. 16")
ax.axhline(0, color=GREY, ls=":", lw=1); ax.axvline(1, color=GREY, ls=":", lw=1)
ax.set_xlabel(r"$\alpha$"); ax.set_ylabel(r"$\partial_\alpha\langle H\rangle$")
ax.set_title("(c) Gradient estimator (Eq. 16)")
ax.legend(frameon=False)

for ax in axs:
    ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig("fig_alpha_scan.png", dpi=200)
print("saved fig_alpha_scan.png and scan_alpha_results.txt")
