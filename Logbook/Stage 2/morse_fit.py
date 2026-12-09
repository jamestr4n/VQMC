"""
morse_fit.py  -  Stage 3, step 4 (Wed 9 Dec): Morse fit to the H2 energy curve.

What it does
------------
1. Loads the final fixed-theta energies E_i +- sigma_i at each separation d_i
   (from step 3's long blocking runs).
2. Fits the Morse potential
       V(r) = D (1 - exp(-a (r - r0)))^2 - D + 2 E_single
   by minimising chi^2 = sum_i ((E_i - V(d_i)) / sigma_i)^2
   with OUR OWN damped Newton's method (no scipy.optimize).
3. Error bars from the curvature of chi^2:  cov = 2 H^{-1}  (H = Hessian of chi^2).
4. Checks those error bars with a parametric bootstrap (refit fake data sets).
5. Refits using only the points near the minimum, to see how much r0 and D
   depend on the fit range.
6. Plots E(d) with both Morse curves and the normalised residuals.

Run:  python morse_fit.py            (writes fig_h2_morse.png, morse_fit_results.txt)
"""
import numpy as np
import matplotlib.pyplot as plt

# --------------------------------------------------------------------------
# 0. Data
# --------------------------------------------------------------------------
E_SINGLE = -0.500000001          # Stage 2 fixed-alpha result (+- 9e-10, negligible)

# Step 3 table: d, E, error (2000 walkers x 5000 steps, blocking errors)
DATA = np.array([
    [0.6, -0.74849, 0.00045],
    [0.8, -0.99356, 0.00038],
    [1.0, -1.09486, 0.00032],
    [1.2, -1.13272, 0.00038],
    [1.3, -1.14013, 0.00027],
    [1.4, -1.14187, 0.00029],
    [1.5, -1.14023, 0.00030],
    [1.6, -1.13674, 0.00028],
    [1.8, -1.12407, 0.00025],
    [2.0, -1.10900, 0.00023],
    [2.5, -1.07182, 0.00019],
    [3.0, -1.04246, 0.00012],
    [4.0, -1.01159, 0.00006],
])


def load_data(path="h2_scan_summary.txt"):
    """Use your own summary file if it loads as columns d, E, err; else the table above."""
    try:
        arr = np.loadtxt(path, usecols=(0, 1, 2))
        print(f"Loaded {len(arr)} points from {path}")
        return arr[:, 0], arr[:, 1], arr[:, 2]
    except Exception:
        print("Using the built-in step-3 table")
        return DATA[:, 0], DATA[:, 1], DATA[:, 2]


# --------------------------------------------------------------------------
# 1. The model and its derivatives with respect to the parameters p = (D, a, r0)
# --------------------------------------------------------------------------
def morse(r, p):
    D, a, r0 = p
    u = np.exp(-a * (r - r0))
    return D * (1 - u) ** 2 - D + 2 * E_SINGLE


def morse_jacobian(r, p):
    """dV/dp for each point. Shape (N, 3). Columns: dV/dD, dV/da, dV/dr0."""
    D, a, r0 = p
    x = r - r0
    u = np.exp(-a * x)
    dV_dD = (1 - u) ** 2 - 1
    dV_da = 2 * D * (1 - u) * x * u
    dV_dr0 = -2 * D * (1 - u) * a * u
    return np.column_stack([dV_dD, dV_da, dV_dr0])


# --------------------------------------------------------------------------
# 2. chi^2, its gradient (analytic) and its Hessian (central differences of the gradient)
# --------------------------------------------------------------------------
def chi2(p, d, E, s):
    return np.sum(((E - morse(d, p)) / s) ** 2)


def chi2_grad(p, d, E, s):
    # d/dp sum ((E - V)/s)^2 = -2 sum (E - V)/s^2 * dV/dp
    resid = (E - morse(d, p)) / s ** 2
    return -2 * morse_jacobian(d, p).T @ resid


def chi2_hessian(p, d, E, s):
    """H_jk = d^2 chi^2 / dp_j dp_k, by central differences of the analytic gradient."""
    p = np.asarray(p, float)
    H = np.zeros((3, 3))
    for k in range(3):
        h = 1e-5 * max(1.0, abs(p[k]))
        dp = np.zeros(3); dp[k] = h
        H[:, k] = (chi2_grad(p + dp, d, E, s) - chi2_grad(p - dp, d, E, s)) / (2 * h)
    return 0.5 * (H + H.T)          # symmetrise (removes tiny rounding asymmetry)


# --------------------------------------------------------------------------
# 3. Our own minimiser: damped Newton (Newton's method from section 12.2 with a safety brake)
# --------------------------------------------------------------------------
def newton_minimise(p0, d, E, s, tol=1e-10, max_iter=200, verbose=False):
    """
    Pure Newton step:   p_new = p - H^{-1} g.
    Far from the minimum H may not be positive definite, and the pure step can go
    uphill. So we solve (H + lam*diag(H)) dp = -g instead:
      lam -> 0 : pure Newton (fast near the minimum)
      lam big  : small step along -g (safe, like gradient descent)
    A step is only accepted if chi^2 goes down; then lam is reduced, else increased.
    """
    p = np.asarray(p0, float)
    c = chi2(p, d, E, s)
    lam = 1e-3
    history = [(0, *p, c)]
    for it in range(1, max_iter + 1):
        g = chi2_grad(p, d, E, s)
        H = chi2_hessian(p, d, E, s)
        stuck = False
        while True:
            A = H + lam * np.diag(np.abs(np.diag(H)))
            try:
                dp = np.linalg.solve(A, -g)
            except np.linalg.LinAlgError:
                lam *= 10; continue
            p_try = p + dp
            if p_try[0] > 0 and p_try[1] > 0:          # keep D, a positive
                c_try = chi2(p_try, d, E, s)
                if c_try < c:
                    break
            lam *= 10
            if lam > 1e12:          # no step lowers chi^2 any more: we are at the minimum
                stuck = True
                break
        if stuck:
            break
        p, c_old, c = p_try, c, c_try
        lam = max(lam / 10, 1e-12)
        history.append((it, *p, c))
        if verbose:
            print(f"  it {it:2d}: D={p[0]:.6f} a={p[1]:.6f} r0={p[2]:.6f} chi2={c:.4f}")
        # converged when the step is tiny compared with the parameters
        if np.max(np.abs(dp) / np.maximum(np.abs(p), 1e-12)) < tol:
            break
    return p, c, np.array(history)


def initial_guess(d, E):
    """Read the starting point off the data: r0 = lowest point, D = depth,
    a from the curvature V''(r0) = 2 D a^2 (parabola through the 3 lowest points)."""
    i = np.argmin(E)
    i = min(max(i, 1), len(E) - 2)
    r0 = d[i]
    D = 2 * E_SINGLE - E[i]
    k = 2 * np.polyfit(d[i - 1:i + 2], E[i - 1:i + 2], 2)[0]   # second derivative
    a = np.sqrt(max(k, 1e-3) / (2 * D))
    return np.array([D, a, r0])


def fit(d, E, s, label="", verbose=False):
    p0 = initial_guess(d, E)
    p, c, hist = newton_minimise(p0, d, E, s, verbose=verbose)
    H = chi2_hessian(p, d, E, s)
    cov = 2 * np.linalg.inv(H)                  # cov ~ 2 H^{-1}
    err = np.sqrt(np.diag(cov))
    dof = len(d) - 3
    return dict(label=label, p=p, err=err, cov=cov, chi2=c, dof=dof,
                p0=p0, n_iter=len(hist) - 1, d=d, E=E, s=s)


# --------------------------------------------------------------------------
# 4. Bootstrap check of the curvature error bars
# --------------------------------------------------------------------------
def bootstrap(res, n_boot=500, seed=1):
    """Make fake data sets E_i + sigma_i * N(0,1) around the best-fit curve, refit each,
    and look at the spread of the fitted parameters. Should match err from 2 H^{-1}."""
    rng = np.random.default_rng(seed)
    d, s, p = res["d"], res["s"], res["p"]
    V = morse(d, p)
    samples = []
    for _ in range(n_boot):
        E_fake = V + s * rng.standard_normal(len(d))
        q, _, _ = newton_minimise(p, d, E_fake, s)
        samples.append(q)
    return np.std(samples, axis=0, ddof=1)


# --------------------------------------------------------------------------
# 5. Physics extras: harmonic vibration and zero-point energy
# --------------------------------------------------------------------------
MU = 1836.15267 / 2              # reduced mass of two protons, in electron masses
HA_TO_EV = 27.211386
HA_TO_CM = 219474.63


def vibration(p):
    """Near r0 the Morse well is a parabola with k = 2 D a^2, so omega = a sqrt(2D/mu)."""
    D, a, _ = p
    omega = a * np.sqrt(2 * D / MU)      # Hartree (hbar = 1)
    zpe = omega / 2
    return omega, zpe


def summary(res):
    D, a, r0 = res["p"]
    eD, ea, er0 = res["err"]
    corr = res["cov"] / np.outer(res["err"], res["err"])
    lines = [
        f"--- {res['label']} ({len(res['d'])} points, d = {res['d'].min()}-{res['d'].max()}) ---",
        f"start guess  D={res['p0'][0]:.4f}  a={res['p0'][1]:.4f}  r0={res['p0'][2]:.4f};"
        f"  Newton iterations: {res['n_iter']}",
        f"D  = {D:.5f} +- {eD:.5f} Ha  ({D*HA_TO_EV:.3f} +- {eD*HA_TO_EV:.3f} eV)",
        f"a  = {a:.4f} +- {ea:.4f} 1/bohr",
        f"r0 = {r0:.4f} +- {er0:.4f} bohr",
        f"V(r0) = 2E_single - D = {2*E_SINGLE - D:.5f} Ha",
        f"chi2 = {res['chi2']:.1f} for {res['dof']} dof  ->  chi2/dof = {res['chi2']/res['dof']:.2f}",
        (f"chi2/dof >> 1: the model doesn't fit, so errors x sqrt(chi2/dof) = "
         + "  ".join(f"{x:.5f}" for x in res['err'] * np.sqrt(res['chi2'] / res['dof']))
         if res['chi2'] / res['dof'] > 3 else "chi2/dof ~ 1: good fit, curvature errors can be trusted"),
        "correlation matrix (D, a, r0):",
        np.array2string(corr, precision=3, suppress_small=True),
    ]
    om, zpe = vibration(res["p"])
    lines.append(f"harmonic omega = {om:.5f} Ha = {om*HA_TO_CM:.0f} cm^-1;  ZPE = {zpe:.5f} Ha;"
                 f"  D0 = D - ZPE = {D - zpe:.5f} Ha ({(D-zpe)*HA_TO_EV:.3f} eV)")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# 6. Main
# --------------------------------------------------------------------------
if __name__ == "__main__":
    d, E, s = load_data()
    out = []

    # (a) all points
    full = fit(d, E, s, label="Fit A: all points", verbose=True)
    out.append(summary(full))

    # (b) only the points near the minimum (where a Morse curve should be good)
    near = (d >= 1.0) & (d <= 2.0)
    loc = fit(d[near], E[near], s[near], label="Fit B: near minimum")
    out.append(summary(loc))

    # (c) an intermediate range, as a third data point for the systematic error
    mid = (d >= 0.8) & (d <= 3.0)
    mid_res = fit(d[mid], E[mid], s[mid], label="Fit C: d = 0.8-3.0")
    out.append(summary(mid_res))

    # Fit-range systematic: spread between the fits
    diff = loc["p"] - full["p"]
    out.append("--- Fit-range dependence (B - A) ---\n"
               f"dD = {diff[0]:+.5f} Ha,  da = {diff[1]:+.4f},  dr0 = {diff[2]:+.4f} bohr\n"
               f"(compare statistical errors of fit B: {loc['err'][0]:.5f}, "
               f"{loc['err'][1]:.4f}, {loc['err'][2]:.4f})")

    # Bootstrap check
    for res in (full, loc):
        bs = bootstrap(res)
        out.append(f"--- Bootstrap check, {res['label']} (500 refits) ---\n"
                   "curvature errors 2H^-1 : " + "  ".join(f"{x:.5f}" for x in res["err"]) + "\n"
                   "bootstrap std          : " + "  ".join(f"{x:.5f}" for x in bs))

    # Comparison with experiment / exact
    out.append("--- Reference values ---\n"
               "exact BO (Kolos-Wolniewicz): r_e = 1.401 bohr, E_min = -1.1745 Ha, D_e = 0.1745 Ha (4.75 eV)\n"
               "experiment: D0 = 4.478 eV = 0.1646 Ha, omega_e = 4401 cm^-1")

    text = "\n\n".join(out)
    print(text)
    with open("morse_fit_results.txt", "w") as f:
        f.write(text + "\n")

    # Private cross-check with scipy (allowed only as a check, not used for results)
    try:
        from scipy.optimize import least_squares
        for res in (full, loc):
            ls = least_squares(lambda q: (res["E"] - morse(res["d"], q)) / res["s"], res["p0"])
            print(f"[scipy cross-check, {res['label']}] D={ls.x[0]:.5f} a={ls.x[1]:.4f} "
                  f"r0={ls.x[2]:.4f}  (max |diff| = {np.max(np.abs(ls.x - res['p'])):.1e})")
    except ImportError:
        pass

    # ---------------- figure ----------------
    BLUE, ORANGE, INK, GRID = "#257de0", "#f47230", "#333333", "#e7e7e7"
    fig, (ax, axr) = plt.subplots(2, 1, figsize=(6.4, 6.4), sharex=True,
                                  gridspec_kw=dict(height_ratios=[3, 1.3], hspace=0.08))
    r = np.linspace(0.5, 4.2, 400)
    ax.plot(r, morse(r, full["p"]), color=BLUE, lw=2,
            label=fr"Morse, all points: $r_0$={full['p'][2]:.3f}, $D$={full['p'][0]:.4f}")
    rb = np.linspace(0.9, 2.2, 200)
    ax.plot(rb, morse(rb, loc["p"]), color=ORANGE, lw=2, ls="--",
            label=fr"Morse, $1.0\leq d\leq 2.0$: $r_0$={loc['p'][2]:.3f}, $D$={loc['p'][0]:.4f}")
    ax.errorbar(d, E, yerr=s, fmt="o", ms=5, color=INK, capsize=2, zorder=5, label="VQMC (fixed θ)")
    ax.axhline(2 * E_SINGLE, color="#8a8a8a", lw=1, ls=":")
    ax.text(4.15, 2 * E_SINGLE + 0.004, r"$2E_{\rm single}=-1$", ha="right", va="bottom",
            fontsize=9, color="#555555")
    ax.plot(1.401, -1.1745, marker="*", ms=11, color="#6a4ce2", ls="none",
            label="exact minimum (1.401, −1.1745)")
    ax.set_ylabel("E  (Hartree)")
    ax.set_ylim(-1.19, -0.72)
    ax.legend(fontsize=8.5, frameon=False, loc="upper right", bbox_to_anchor=(1.0, 0.93))
    ax.grid(color=GRID, lw=0.6)

    for res, col, mk, lab in ((full, BLUE, "o", "all points"), (loc, ORANGE, "s", "near minimum")):
        pull = (res["E"] - morse(res["d"], res["p"])) / res["s"]
        axr.plot(res["d"], pull, mk, color=col, ms=5, ls="-", lw=1, label=lab)
    axr.legend(fontsize=8.5, frameon=False, loc="lower right")
    axr.axhline(0, color="#8a8a8a", lw=1)
    axr.set_ylabel(r"$(E_i - V_i)/\sigma_i$")
    axr.set_xlabel("d  (bohr)")
    axr.grid(color=GRID, lw=0.6)
    for a_ in (ax, axr):
        a_.spines[["top", "right"]].set_visible(False)
    fig.savefig("fig_h2_morse.png", dpi=200, bbox_inches="tight")
    print("saved fig_h2_morse.png")
