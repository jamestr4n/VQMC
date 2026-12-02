"""
VQMC Stage 1, Day 4: energies of the 1D harmonic oscillator (hbar = m = omega = 1).

    H   = -1/2 d^2/dx^2 + 1/2 x^2
    E_L = (H psi)/psi = -1/2 psi''/psi + 1/2 x^2
    <H> ~ (1/N) sum_i E_L(x_i),   with x_i sampled from |psi|^2 by Metropolis

Parts:
  1. <H> for psi_0 ... psi_4, compared with n + 1/2
  2. Error bars by blocking (correlated Metropolis samples)
  3. Zero-variance property: spread of E_L for exact eigenstates
  4. Extension: trial psi_alpha = exp(-alpha x^2 / 2), compare with (alpha + 1/alpha)/4
"""
import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(seed=42)


# =====================================================================
# Day 3 pieces (unchanged)
# =====================================================================
def hermite(n, x):
    """Physicists' Hermite polynomial by recurrence H_{k+1} = 2x H_k - 2k H_{k-1}."""
    h_prev, h = np.ones_like(x), 2 * x
    if n == 0:
        return h_prev
    for k in range(1, n):
        h_prev, h = h, 2 * x * h - 2 * k * h_prev
    return h


def metropolis(log_prob, n_walkers, n_dims, n_steps, delta, n_burn, x0=None):
    """Returns samples of shape (n_steps - n_burn, n_walkers, n_dims) and the acceptance rate."""
    x = rng.normal(size=(n_walkers, n_dims)) if x0 is None else x0.copy()
    lp = log_prob(x)
    samples = np.empty((n_steps - n_burn, n_walkers, n_dims))
    n_accept = 0
    for step in range(n_steps):
        x_new = x + delta * rng.normal(size=x.shape)
        lp_new = log_prob(x_new)
        accept = np.log(rng.uniform(size=n_walkers)) < (lp_new - lp)
        x[accept] = x_new[accept]
        lp[accept] = lp_new[accept]
        if step >= n_burn:
            samples[step - n_burn] = x
            n_accept += accept.sum()
    return samples, n_accept / ((n_steps - n_burn) * n_walkers)


# =====================================================================
# Day 4, new pieces
# =====================================================================
def second_derivative_5pt(f, x, h=2e-3):
    """5-point stencil from Day 2, error O(h^4). h = 2e-3 is near the optimum eps^(1/6)."""
    return (-f(x + 2*h) + 16*f(x + h) - 30*f(x) + 16*f(x - h) - f(x - 2*h)) / (12 * h**2)


def local_energy(psi, x, h=2e-3):
    """E_L(x) = -1/2 psi''(x)/psi(x) + 1/2 x^2, with psi'' from the 5-point stencil."""
    return -0.5 * second_derivative_5pt(psi, x, h) / psi(x) + 0.5 * x**2


def blocking_error(series, block_size):
    """Standard error of the mean of a correlated time series, by blocking.
    Chop the series into blocks of length block_size, average each block,
    and use the spread of the block averages."""
    n_blocks = len(series) // block_size
    blocks = series[:n_blocks * block_size].reshape(n_blocks, block_size).mean(axis=1)
    return blocks.std(ddof=1) / np.sqrt(n_blocks)


def estimate_energy(psi, n_walkers=500, n_steps=10_000, n_burn=1_000, delta=2.0, block_size=200):
    """Sample |psi|^2, evaluate E_L at every sample, return everything needed for the report."""
    log_prob = lambda x: np.log(psi(x[:, 0])**2 + 1e-300)
    samples, acc = metropolis(log_prob, n_walkers, 1, n_steps, delta, n_burn)
    x = samples[:, :, 0]                        # shape (steps, walkers)
    EL = local_energy(psi, x)                   # E_L at every sample, same shape

    E_mean = EL.mean()
    N = EL.size
    err_naive = EL.std(ddof=1) / np.sqrt(N)     # pretends all N samples are independent

    # Walkers are independent of each other; the correlation runs along the chain (time).
    # So average over walkers at each step, then block the resulting time series.
    series = EL.mean(axis=1)
    err_block = blocking_error(series, block_size)

    return dict(E=E_mean, err_naive=err_naive, err_block=err_block,
                sigma_EL=EL.std(ddof=1), acc=acc, series=series, EL=EL, x=x)


# =====================================================================
# Part 1 + 3: eigenstates n = 0..4
# =====================================================================
print("Part 1: eigenstates (exact E = n + 1/2)")
print(f"{'n':>2} {'<H>':>14} {'naive err':>11} {'block err':>11} {'sigma(E_L)':>11} {'|<H>-exact|':>12} {'acc':>5}")
eigen_results = {}
for n in range(5):
    psi_n = lambda x, n=n: hermite(n, x) * np.exp(-x**2 / 2)
    r = estimate_energy(psi_n)
    eigen_results[n] = r
    print(f"{n:>2} {r['E']:>14.10f} {r['err_naive']:>11.2e} {r['err_block']:>11.2e} "
          f"{r['sigma_EL']:>11.2e} {abs(r['E'] - (n + 0.5)):>12.2e} {r['acc']:>5.2f}")

# Figure 1: E_L(x) - (n + 1/2) at the samples, showing it's flat to FD accuracy (zero variance)
fig, axes = plt.subplots(1, 5, figsize=(16, 3.2), sharey=True)
for n, ax in enumerate(axes):
    r = eigen_results[n]
    xs = r['x'][::50].ravel()                   # thin out so the scatter plot stays light
    dev = (local_energy(lambda x: hermite(n, x) * np.exp(-x**2 / 2), xs)) - (n + 0.5)
    ax.plot(xs, np.abs(dev) + 1e-18, ".", ms=1, alpha=0.4)
    ax.set_yscale("log")
    ax.set_title(f"n = {n}")
    ax.set_xlabel("x")
axes[0].set_ylabel(r"$|E_L(x) - (n+\frac{1}{2})|$")
fig.suptitle("Zero-variance property: deviation of $E_L$ from n + 1/2 is pure finite-difference error")
fig.tight_layout()
fig.savefig("day4_zero_variance.png", dpi=150)


# =====================================================================
# Part 2: blocking analysis, shown on a NON-eigenstate (alpha = 0.6) where E_L really fluctuates
# =====================================================================
alpha_demo = 0.6
psi_demo = lambda x: np.exp(-alpha_demo * x**2 / 2)
r_demo = estimate_energy(psi_demo, delta=2.4 / np.sqrt(2 * alpha_demo))
block_sizes = np.unique(np.logspace(0, np.log10(len(r_demo['series']) // 16), 30).astype(int))
block_errs = [blocking_error(r_demo['series'], b) for b in block_sizes]

fig, ax = plt.subplots(figsize=(6, 4))
ax.semilogx(block_sizes, block_errs, "o-", label="blocking error")
ax.axhline(r_demo['err_naive'], color="r", ls="--", label=r"naive $\sigma/\sqrt{N}$")
ax.set_xlabel("block size (Metropolis steps)")
ax.set_ylabel(r"error on $\langle H \rangle$")
ax.set_title(rf"Blocking analysis, $\alpha = {alpha_demo}$")
ax.legend()
fig.tight_layout()
fig.savefig("day4_blocking.png", dpi=150)
print(f"\nPart 2: blocking at alpha = {alpha_demo}: naive err = {r_demo['err_naive']:.2e}, "
      f"plateau err ~ {block_errs[-1]:.2e}  (ratio {block_errs[-1] / r_demo['err_naive']:.1f})")


# =====================================================================
# Part 4: variational scan over alpha
# =====================================================================
alphas = np.linspace(0.4, 2.5, 15)
E_mc, E_err, sig = [], [], []
for a in alphas:
    psi_a = lambda x, a=a: np.exp(-a * x**2 / 2)
    r = estimate_energy(psi_a, n_steps=6_000, delta=2.4 / np.sqrt(2 * a))   # delta scaled to the width 1/sqrt(2 alpha)
    E_mc.append(r['E']); E_err.append(r['err_block']); sig.append(r['sigma_EL'])
E_mc, E_err, sig = map(np.array, (E_mc, E_err, sig))

print("\nPart 4: variational scan")
print(f"{'alpha':>6} {'<H> MC':>10} {'err':>9} {'exact':>9} {'sigma(E_L)':>11}")
for a, E, e, s in zip(alphas, E_mc, E_err, sig):
    print(f"{a:>6.3f} {E:>10.5f} {e:>9.1e} {0.25 * (a + 1/a):>9.5f} {s:>11.2e}")

a_fine = np.linspace(0.35, 2.6, 300)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
ax1.plot(a_fine, 0.25 * (a_fine + 1 / a_fine), "k-", label=r"exact $\frac{1}{4}(\alpha + 1/\alpha)$")
ax1.errorbar(alphas, E_mc, yerr=E_err, fmt="o", ms=4, capsize=3, label="Monte Carlo")
ax1.axhline(0.5, color="grey", ls=":", lw=1)
ax1.set_xlabel(r"$\alpha$"); ax1.set_ylabel(r"$\langle H \rangle$")
ax1.set_title("Variational principle: minimum 1/2 at α = 1")
ax1.legend()
ax2.plot(a_fine, np.abs(1 - a_fine**2) / np.sqrt(8) / a_fine, "k-", label="exact")
ax2.plot(alphas, sig, "o", ms=4, label="Monte Carlo")
ax2.set_xlabel(r"$\alpha$"); ax2.set_ylabel(r"$\sigma(E_L)$")
ax2.set_title("Spread of local energy: zero at the exact ground state")
ax2.legend()
fig.tight_layout()
fig.savefig("day4_variational.png", dpi=150)
print("\nSaved day4_zero_variance.png, day4_blocking.png, day4_variational.png")
