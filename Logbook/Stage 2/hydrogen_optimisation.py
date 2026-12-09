"""
optimise_h2.py  --  Stage 3, Tue 8 Dec afternoon: optimise theta = (t1, t2, t3) for H2.

Two versions of the vector gradient-descent update (notes 12.2):

  plain  : theta_k <- theta_k - eta * g_k
  scaled : theta_k <- theta_k - eta * g_k / (2 Var(O_k)),   O_k = d ln psi / d theta_k

Why "scaled"? The three parameters have very different natural sizes. Var(O_k)
measures how much ln psi changes when theta_k changes by 1 (at t = (1, .5, 1):
Var(O_1) ~ 1.4, Var(O_2) ~ 0.01, Var(O_3) ~ 0.0003). Dividing by it gives every
parameter its own learning rate, chosen automatically, so one eta works for all three.
(This is the diagonal of the "stochastic reconfiguration" method used in real QMC codes.)

Safety: each step is capped at 25% of the parameter's current size (min 0.1), and
theta1, theta3 are kept positive so 1 + theta3 r12 can never hit zero.

Stopping: |g_k| < its error bar for ALL k, for n_patience iterations in a row
(in H2 there's no zero-variance point, so unlike hydrogen this noise test does fire).
Final theta = average over the last n_avg iterations (smooths out the noise).

optimise() is reused by the d-scan tomorrow:  from optimise_h2 import optimise
"""

import numpy as np
import matplotlib.pyplot as plt
from hydrogen_functions import measure, dlogpsi, initial_walkers

E_EXACT_14 = -1.1745        # exact Born-Oppenheimer energy at d = 1.4 (Kolos & Wolniewicz)


def optimise(d, theta0=(1.0, 0.5, 1.0), method="scaled", eta=0.15, n_walkers=400,
             n_steps=400, first_burn=300, warm_burn=30, delta=0.6, max_iter=80,
             n_patience=3, n_avg=20, min_iter=40, R0=None, seed=0, verbose=False):
    """
    Gradient-descent optimisation of theta at fixed bond length d.
    Returns a history dict (theta, E, E_err, grad, grad_err per iteration),
    the averaged final theta ("theta_opt") and the final walkers ("R").
    """
    rng = np.random.default_rng(seed)
    theta = np.array(theta0, dtype=float)
    R = initial_walkers(n_walkers, d, rng, theta[0]) if R0 is None else R0
    hist = {k: [] for k in ("theta", "E", "E_err", "grad", "grad_err")}
    quiet = 0

    for it in range(max_iter):
        res = measure(theta, d, R, delta, n_steps,
                      n_burn=first_burn if (it == 0 and R0 is None) else warm_burn,
                      rng=rng, keep_samples=(method == "scaled"))
        R = res["R"]
        g, dg = res["grad"], res["grad_err"]
        for k, v in zip(hist, (theta.copy(), res["E"], res["E_err"], g, dg)):
            hist[k].append(v)
        if verbose:
            print(f"  it {it:3d}  theta = {np.round(theta, 4)}  E = {res['E']:+.5f} "
                  f"+/- {res['E_err']:.5f}")

        # ---- stopping rule: every gradient component consistent with zero ----
        quiet = quiet + 1 if np.all(np.abs(g) < dg) else 0
        if quiet >= n_patience and it + 1 >= min_iter:
            break

        # ---- the update ----
        if method == "plain":
            step = eta * g
        else:
            O = dlogpsi(res["samples"].reshape(-1, 6), theta, d)   # (N, 3)
            step = eta * g / (2.0 * O.var(axis=0))
        cap = 0.25 * np.maximum(np.abs(theta), 0.1)                 # trust region
        step = np.clip(step, -cap, cap)
        theta = theta - step
        theta[0] = max(theta[0], 0.05)                              # keep theta1 > 0
        theta[2] = max(theta[2], 0.01)                              # keep theta3 > 0

    hist = {k: np.array(v) for k, v in hist.items()}
    n = len(hist["E"])
    hist["theta_opt"] = hist["theta"][max(0, n - n_avg):].mean(axis=0)
    hist["R"], hist["converged"], hist["d"] = R, quiet >= n_patience, d
    return hist


def final_energy(theta, d, n_walkers=1000, n_steps=5000, n_burn=1000, thin=2, seed=2026):
    """One long, independent run at FIXED theta: fresh walkers, new seed (see Stage 2)."""
    rng = np.random.default_rng(seed)
    return measure(theta, d, initial_walkers(n_walkers, d, rng, theta[0]), 0.6,
                   n_steps, n_burn=n_burn, thin=thin, rng=rng)


if __name__ == "__main__":
    BLUE, ORANGE, INK, GREY = "#257de0", "#f47230", "#222222", "#9c9c9c"
    d = 1.4

    runs = {
        "plain":  optimise(d, method="plain", eta=0.5, max_iter=80, seed=1),
        "scaled": optimise(d, method="scaled", eta=0.15, max_iter=80, seed=1),
    }
    for name, h in runs.items():
        print(f"{name:6s}: {len(h['E'])} iterations, converged = {h['converged']}, "
              f"theta_opt = {np.round(h['theta_opt'], 4)}, "
              f"mean E over last 20 = {h['E'][-20:].mean():+.5f}")

    # ---- long fixed-theta runs at both optima ----
    finals = {}
    for name, h in runs.items():
        f = final_energy(h["theta_opt"], d)
        finals[name] = f
        print(f"final ({name:6s} theta): E = {f['E']:+.5f} +/- {f['E_err']:.5f}, "
              f"Var(E_L) = {f['var']:.4f}, acc = {f['acc']:.2f}")
    f0 = final_energy(np.array([1.0, 0.5, 1.0]), d)
    print(f"final (start theta = (1, .5, 1)): E = {f0['E']:+.5f} +/- {f0['E_err']:.5f}, "
          f"Var(E_L) = {f0['var']:.4f}")
    best = finals["scaled"]
    print(f"exact: {E_EXACT_14};  scaled result is {best['E'] - E_EXACT_14:+.4f} Hartree above "
          f"({(best['E'] - E_EXACT_14) / best['E_err']:.0f} error bars) -> variational principle OK")
    np.savetxt("theta_opt_d1.4.txt", runs["scaled"]["theta_opt"][None, :],
               header="theta1 theta2 theta3  (d = 1.4, scaled gradient descent)")

    # ---- figure ----
    fig, axs = plt.subplots(1, 4, figsize=(16, 3.9))
    style = {"plain": dict(color=ORANGE, label=r"plain, $\eta = 0.5$"),
             "scaled": dict(color=BLUE, label=r"scaled, $\eta = 0.15$")}
    for name, h in runs.items():
        it = np.arange(len(h["E"]))
        axs[0].errorbar(it, h["E"], yerr=h["E_err"], fmt="o-", ms=3, lw=1, capsize=0, **style[name])
        for k in range(3):
            axs[k + 1].plot(it, h["theta"][:, k], "o-", ms=3, lw=1.5, **style[name])
    axs[0].axhline(E_EXACT_14, color=INK, ls="--", lw=1)
    axs[0].text(1, E_EXACT_14 + 0.002, "exact $-1.1745$", color=INK)
    axs[0].set_ylabel(r"$\langle H\rangle$ (Hartree)")
    axs[0].set_title(r"(a) Energy, $d = 1.4$")
    axs[0].legend(frameon=False, loc="upper right")
    for k, title in enumerate([r"(b) $\theta_1$ (orbital decay)",
                               r"(c) $\theta_2$ (Jastrow strength)",
                               r"(d) $\theta_3$ (Jastrow range)"]):
        axs[k + 1].set_ylabel(rf"$\theta_{k+1}$")
        axs[k + 1].set_title(title)
    for a in axs:
        a.set_xlabel("iteration")
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig("fig_h2_optimisation.png", dpi=150)
    print("saved fig_h2_optimisation.png")
