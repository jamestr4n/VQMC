"""
optimise_alpha.py  --  Fri 4 Dec, steps 2 and 3.

Step 2: gradient descent on alpha,
            alpha_{n+1} = alpha_n - eta * d<H>/d alpha     (gradient from Eq. 16)
        start alpha_0 = 0.5, warm-start the walkers between iterations,
        stop when |gradient| < max(its own error bar, tol) for 3 iterations in a row.
        (For hydrogen the error bar shrinks WITH the gradient -- zero variance -- so the
         noise test alone never fires; tol = 1e-6 is plenty because the energy error
         is (alpha - 1)^2 / 2 ~ 1e-12. For H2 the noise test is the one that fires.)
        Run for eta = 0.3, 0.4, 0.5 to check the predicted convergence factor (1 - eta).

Step 3: ONE long, independent run at the final alpha (fresh walkers, new seed,
        its own burn-in, none of the optimisation samples reused) -> final <H> +/- error.
"""

import numpy as np
import matplotlib.pyplot as plt
from vqmc_core import vmc_measure, log_prob_H, local_energy_H, dlogpsi_H, blocking

BLUE, ORANGE, AQUA, INK, GREY = "#257de0", "#f47230", "#00b894", "#222222", "#9c9c9c"


def measure(alpha, R0, n_steps, n_burn, rng, **kw):
    """One VMC measurement for hydrogen at fixed alpha."""
    return vmc_measure(
        log_prob=lambda X: log_prob_H(X, alpha),
        local_energy=lambda X: local_energy_H(X, alpha),
        dlogpsi=lambda X: dlogpsi_H(X, alpha),
        R0=R0, delta=1.0 / alpha, n_steps=n_steps, n_burn=n_burn, rng=rng, **kw)


def gradient_descent(alpha0=0.5, eta=0.4, n_walkers=400, n_steps=300,
                     first_burn=500, warm_burn=30, n_patience=3, max_iter=80, tol=1e-6, seed=0):
    """
    Returns a history dict with alpha, E, E_err, grad, grad_err at every iteration,
    plus the final walkers.
    """
    rng = np.random.default_rng(seed)
    alpha = alpha0
    R = rng.standard_normal((n_walkers, 3)) / alpha
    hist = {k: [] for k in ("alpha", "E", "E_err", "grad", "grad_err")}
    quiet = 0                                   # iterations in a row with |grad| < err

    for it in range(max_iter):
        # Warm start: reuse last iteration's walkers. alpha has only changed a little,
        # so a short re-burn is enough instead of the full burn-in every time.
        res = measure(alpha, R, n_steps, first_burn if it == 0 else warm_burn, rng)
        R = res["R"]
        g, dg = res["grad"][0], res["grad_err"][0]

        for k, v in zip(hist, (alpha, res["E"], res["E_err"], g, dg)):
            hist[k].append(v)

        # stopping rule: gradient indistinguishable from zero, several times in a row
        quiet = quiet + 1 if abs(g) < max(dg, tol) else 0
        if quiet >= n_patience:
            break

        alpha = alpha - eta * g                 # the gradient-descent update

    hist = {k: np.array(v) for k, v in hist.items()}
    hist["R"], hist["eta"], hist["converged"] = R, eta, quiet >= n_patience
    return hist


# =============================================================== step 2: optimise
# (i) the real optimisation, with the stopping rule
main = gradient_descent(eta=0.4, seed=4)
alpha_opt = main["alpha"][-1]
print(f"eta = 0.4 with stopping rule: stopped after {len(main['alpha'])} iterations, "
      f"converged = {main['converged']}, alpha_opt = {alpha_opt:.10f}, "
      f"|grad| = {abs(main['grad'][-1]):.1e} +/- {main['grad_err'][-1]:.1e}")

# (ii) for the convergence-rate plot only: no stopping (tol=0, 60 iterations),
#      to see the (1 - eta)^n decay and where it hits the floor
runs = {eta: gradient_descent(eta=eta, tol=0.0, max_iter=60, seed=int(eta * 10))
        for eta in (0.3, 0.4, 0.5)}

for eta, h in runs.items():
    n = len(h["alpha"])
    # measured convergence factor: slope of log|alpha_n - 1| over the first iterations
    m = min(15, n - 1)
    rate = np.exp(np.polyfit(np.arange(m), np.log(abs(h["alpha"][:m] - 1)), 1)[0])
    print(f"eta = {eta} (no stopping): floor |alpha-1| ~ {np.median(abs(h['alpha'][-15:] - 1)):.0e}, "
          f"measured factor per step = {rate:.3f} (predicted 1 - eta = {1 - eta:.3f})")


# =============================================================== step 3: final fixed-alpha run
rng = np.random.default_rng(2026)                       # new seed -> independent run
R_fresh = rng.standard_normal((1000, 3)) / alpha_opt     # fresh walkers, not the optimiser's
final = measure(alpha_opt, R_fresh, n_steps=10000, n_burn=1000, rng=rng)
naive = final["E_series"].std(ddof=1) / np.sqrt(len(final["E_series"]))

print("\n=== Final run at fixed alpha ===")
print(f"alpha_opt          = {alpha_opt:.12f}")
print(f"<H>                = {final['E']:.12f} +/- {final['E_err']:.1e}   (blocking)")
print(f"naive error        = {naive:.1e}")
print(f"Var(E_L)           = {final['var']:.1e}")
print(f"acceptance         = {final['acc']:.3f}")
print(f"<H> + 0.5          = {final['E'] + 0.5:.1e}")
print(f"samples used       = {1000 * 10000:,}")


np.savetxt("alpha_opt.txt", [alpha_opt])

# =============================================================== figure
fig, axs = plt.subplots(1, 3, figsize=(13, 4))
it = np.arange(len(main["alpha"]))

ax = axs[0]
ax.plot(it, main["alpha"], "o-", color=BLUE, ms=4, lw=1.5)
ax.axhline(1, color=INK, ls="--", lw=1, label=r"exact $\alpha = 1$")
ax.set_xlabel("iteration $n$"); ax.set_ylabel(r"$\alpha_n$")
ax.set_title(rf"(a) $\alpha$ from $\alpha_0 = 0.5$, $\eta = 0.4$ (stopped at $n={it[-1]}$)")
ax.legend(frameon=False)

ax = axs[1]
ax.errorbar(it, main["E"], yerr=main["E_err"], fmt="o-", color=ORANGE, ms=4, lw=1.5, capsize=2)
ax.axhline(-0.5, color=INK, ls="--", lw=1, label=r"exact $-\frac{1}{2}$")
ax.set_xlabel("iteration $n$"); ax.set_ylabel(r"$\langle H\rangle$ (Hartree)")
ax.set_title(r"(b) Energy during optimisation")
ax.legend(frameon=False)

ax = axs[2]
for (eta, h), col in zip(runs.items(), (AQUA, BLUE, ORANGE)):
    n = np.arange(len(h["alpha"]))
    ax.semilogy(n, abs(h["alpha"] - 1), "o", color=col, ms=4, label=rf"$\eta = {eta}$")
    ax.semilogy(n, 0.5 * (1 - eta) ** n, "-", color=col, lw=1, alpha=0.7)
ax.set_ylim(1e-13, 1)
ax.set_xlabel("iteration $n$"); ax.set_ylabel(r"$|\alpha_n - 1|$")
ax.set_title(r"(c) No stopping: lines are $0.5(1-\eta)^n$")
ax.axhline(1e-6, color=GREY, ls=":", lw=1)
ax.text(1, 2e-6, "tol", color=INK, fontsize=9)
ax.text(0.97, 0.06, "floor: finite-difference\nerror in $E_L$ near the cusp", transform=ax.transAxes,
        ha="right", va="bottom", color=INK, fontsize=9)
ax.legend(frameon=False, loc="upper right")

for ax in axs:
    ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig("fig_optimisation.png", dpi=200)
print("\nsaved fig_optimisation.png and alpha_opt.txt")
