"""
validate_sampler.py  --  "verify the random sampling works with 3 variables".

Checks:
  (a) histogram of r   vs  P(r) = 4 alpha^3 r^2 exp(-2 alpha r)
  (b) histogram of x   vs  p(x) = (alpha/2)(1 + 2 alpha |x|) exp(-2 alpha |x|)
  (c) acceptance rate vs step size, showing that delta = c/alpha keeps it fixed
  (d) burn-in: walkers started far away relax to <r> = 3/(2 alpha)
  plus a printed table of <r> (with error bars) vs the exact 3/(2 alpha).
"""

import numpy as np
import matplotlib.pyplot as plt
from vqmc_core import metropolis, log_prob_H, radius, P_r_exact, p_x_exact

BLUE, ORANGE, AQUA, INK, GREY = "#257de0", "#f47230", "#00b894", "#222222", "#9c9c9c"
rng = np.random.default_rng(1)
d = 3

# ---------------------------------------------------------------- (c) tune the step size
# The wavefunction's width is ~1/alpha, so write delta = c/alpha and find a good c.
cs = np.logspace(-1, 1, 15)
acc = {}
for alpha in (0.5, 1.0, 2.0):
    lp = lambda R, a=alpha: log_prob_H(R, a)
    acc[alpha] = []
    for c in cs:
        R0 = rng.standard_normal((500, d)) / alpha
        _, a_rate, _ = metropolis(lp, R0, c / alpha, n_steps=200, n_burn=200, rng=rng)
        acc[alpha].append(a_rate)
    acc[alpha] = np.array(acc[alpha])

C = 1.0     # chosen constant: delta = 1/alpha gives ~50% acceptance (see panel c)
print(f"Using delta = {C}/alpha")

# ---------------------------------------------------------------- main run at alpha = 1
alpha = 1.0
lp = lambda R: log_prob_H(R, alpha)
n_walkers = 1000
R0 = rng.standard_normal((n_walkers, d))
samples, a_rate, R_final = metropolis(lp, R0, C / alpha, n_steps=4000,
                                      n_burn=500, thin=5, rng=rng)
print(f"alpha = 1: acceptance = {a_rate:.3f}, samples kept = {samples.shape[0]*n_walkers}")
X = samples.reshape(-1, d)            # flatten (n_kept, n_walkers, 3) -> (N, 3)
r = radius(X)

# ---------------------------------------------------------------- <r> table for several alpha
print("\n alpha | acceptance |   <r> (MC)        | exact 3/(2 alpha)")
for a in (0.5, 1.0, 2.0):
    lpa = lambda R, a=a: log_prob_H(R, a)
    s, ar, _ = metropolis(lpa, rng.standard_normal((n_walkers, d)) / a, C / a,
                          n_steps=4000, n_burn=500, thin=5, rng=rng)
    r_s = radius(s.reshape(-1, d)).reshape(s.shape[0], n_walkers)
    # Each walker is an independent chain, so its time-average is an independent
    # estimate of <r>. Their spread gives an honest error bar even though
    # successive steps of one walker are correlated.
    walker_means = r_s.mean(axis=0)
    mean = walker_means.mean()
    err = walker_means.std(ddof=1) / np.sqrt(n_walkers)
    print(f"  {a:3.1f}  |   {ar:.3f}    | {mean:.4f} +/- {err:.4f} | {1.5/a:.4f}"
          f"   ({(mean - 1.5/a)/err:+.1f} sigma)")

# ---------------------------------------------------------------- (d) burn-in trace
R_far = np.zeros((n_walkers, d)); R_far[:, 0] = 10.0     # every walker starts at r = 10
trace_samples, _, _ = metropolis(lp, R_far, C / alpha, n_steps=300, n_burn=0, rng=rng)
trace = radius(trace_samples.reshape(-1, d)).reshape(300, n_walkers).mean(axis=1)

# ---------------------------------------------------------------- figure
fig, axs = plt.subplots(2, 2, figsize=(10, 8))

ax = axs[0, 0]
ax.hist(r, bins=120, range=(0, 8), density=True, color=BLUE, alpha=0.55,
        label="Metropolis samples")
rr = np.linspace(0, 8, 400)
ax.plot(rr, P_r_exact(rr, alpha), color=INK, lw=2, label=r"$4\alpha^3 r^2 e^{-2\alpha r}$")
ax.set_xlabel(r"$r$ (Bohr radii)"); ax.set_ylabel(r"$P(r)$")
ax.set_title(r"(a) Radial distribution, $\alpha = 1$")
ax.legend(frameon=False)

ax = axs[0, 1]
ax.hist(X[:, 0], bins=160, range=(-6, 6), density=True, color=BLUE, alpha=0.55,
        label="Metropolis samples")
xx = np.linspace(-6, 6, 600)
ax.plot(xx, p_x_exact(xx, alpha), color=INK, lw=2,
        label=r"$\frac{\alpha}{2}(1+2\alpha|x|)e^{-2\alpha|x|}$")
ax.set_xlabel(r"$x$ (Bohr radii)"); ax.set_ylabel(r"$p(x)$")
ax.set_title(r"(b) Marginal of one coordinate, $\alpha = 1$")
ax.legend(frameon=False)

ax = axs[1, 0]
for a, col in ((0.5, BLUE), (1.0, ORANGE), (2.0, AQUA)):
    ax.semilogx(cs, acc[a], "o-", color=col, lw=2, ms=5, label=rf"$\alpha = {a}$")
ax.axhspan(0.3, 0.6, color=GREY, alpha=0.15, lw=0)
ax.text(0.12, 0.62, "target 30–60%", color=INK)
ax.axvline(C, color=GREY, ls=":", lw=1)
ax.set_xlabel(r"$c$ in step size $\delta = c/\alpha$"); ax.set_ylabel("acceptance rate")
ax.set_title(r"(c) Curves collapse when $\delta \propto 1/\alpha$")
ax.legend(frameon=False)

ax = axs[1, 1]
ax.plot(np.arange(1, 301), trace, color=BLUE, lw=2, label=r"walker-average $r$")
ax.axhline(1.5 / alpha, color=INK, ls="--", lw=1.2, label=r"exact $\langle r\rangle = 3/(2\alpha)$")
ax.set_xlabel("Metropolis step"); ax.set_ylabel(r"mean $r$ over walkers")
ax.set_title(r"(d) Burn-in from $r = 10$")
ax.legend(frameon=False)

for ax in axs.flat:
    ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig("fig_sampler_validation.png", dpi=200)
print("\nsaved fig_sampler_validation.png")
