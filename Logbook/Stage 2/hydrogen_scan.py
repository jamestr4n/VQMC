"""
scan_h2.py  --  Stage 3, Tue 8 Dec evening (step 3): the bond-length scan.

For each separation d:
  1. optimise theta = (t1, t2, t3) with the scaled gradient descent from optimise_h2.py
     - d = 1.4 starts cold from theta = (1, 0.5, 1)
     - every other d starts from the optimal theta of its NEIGHBOUR (warm start):
       the scan runs 1.4 -> 1.5 -> ... -> 4.0, then 1.4 -> 1.3 -> ... -> 0.6
  2. final theta = average over the last 20 iterations (Polyak averaging)
  3. one long, independent run at that FIXED theta -> <H>(d) with a blocking error bar
  4. save the result for this d to disk straight away (np.savez), so a crash loses nothing.
     If you re-run the script, any d that is already saved is skipped (it resumes).

Output: scan_results/d_X.XX.npz (one per d), h2_scan_summary.txt, fig_h2_scan.png
Next step (Morse fit) reads h2_scan_summary.txt.
"""

import os
import time
import numpy as np
import matplotlib.pyplot as plt
from hydrogen_optimisation import optimise, final_energy, E_EXACT_14
from hydrogen_functions import measure, initial_walkers
from vqmc_core import blocking_error

D_LIST = [0.6, 0.8, 1.0, 1.2, 1.3, 1.4, 1.5, 1.6, 1.8, 2.0, 2.5, 3.0, 4.0]
D_START = 1.4                      # where the scan begins (we already know it works here)
THETA_COLD = (1.0, 0.5, 1.0)       # cusp-condition starting guess, used only at D_START
OUT = "scan_results"
os.makedirs(OUT, exist_ok=True)


def fname(d):
    return os.path.join(OUT, f"d_{d:.2f}.npz")


def scan_order(d_list, d_start):
    """
    Returns a list of (d, neighbour) pairs in the order to run them.
    neighbour = the already-finished d whose theta_opt we warm-start from (None = cold).
    """
    d_list = sorted(d_list)
    i0 = d_list.index(d_start)
    order = [(d_list[i0], None)]
    for i in range(i0 + 1, len(d_list)):          # outwards to large d
        order.append((d_list[i], d_list[i - 1]))
    for i in range(i0 - 1, -1, -1):               # then inwards to small d
        order.append((d_list[i], d_list[i + 1]))
    return order


def run_one(d, theta0, cold):
    """Optimise at one d, then do the long fixed-theta run. Returns a dict to save."""
    seed = int(round(100 * d))                    # different random numbers for every d
    t0 = time.time()
    h = optimise(d, theta0=theta0, seed=seed,
                 min_iter=40 if cold else 25,     # warm starts are already near the optimum
                 n_avg=20)
    theta_opt = h["theta_opt"]                    # Polyak average of the last 20 iterations
    f = final_energy(theta_opt, d, n_walkers=2000, n_steps=5000, seed=10_000 + seed)
    return dict(d=d, theta0=np.array(theta0), theta_opt=theta_opt,
                E=f["E"], E_err=f["E_err"], var=f["var"], var_err=f["var_err"], acc=f["acc"],
                n_iter=len(h["E"]), converged=h["converged"],
                hist_theta=h["theta"], hist_E=h["E"], hist_E_err=h["E_err"],
                hist_grad=h["grad"], hist_grad_err=h["grad_err"],
                seconds=time.time() - t0)


def load_all(d_list):
    """Read every saved d back in, sorted by d."""
    rows = [dict(np.load(fname(d))) for d in sorted(d_list) if os.path.exists(fname(d))]
    return rows


def write_summary(rows):
    """Plain-text table of everything finished so far (rewritten after every d)."""
    with open("h2_scan_summary.txt", "w") as fh:
        fh.write("# d  E  E_err  var  theta1  theta2  theta3  n_iter  converged\n")
        for r in rows:
            t = r["theta_opt"]
            fh.write(f"{float(r['d']):.2f} {float(r['E']):.6f} {float(r['E_err']):.6f} "
                     f"{float(r['var']):.5f} {t[0]:.5f} {t[1]:.5f} {t[2]:.5f} "
                     f"{int(r['n_iter'])} {int(r['converged'])}\n")


def symmetry_check(theta, d, seed=7):
    """
    The density must be symmetric about x = 0 (the bond midpoint) and about y = 0, z = 0.
    Sample both electrons, then check  <x> = 0  and  P(x > 0) = 1/2  within error bars.
    """
    rng = np.random.default_rng(seed)
    res = measure(theta, d, initial_walkers(1000, d, rng, theta[0]), 0.6,
                  n_steps=2000, n_burn=500, thin=2, rng=rng, keep_samples=True)
    S = res["samples"]                                  # (steps, walkers, 6)
    xs = np.concatenate([S[:, :, 0], S[:, :, 3]], axis=1)   # x of both electrons
    out = {}
    for name, series in (("<x>", xs.mean(axis=1)),
                         ("P(x>0)", (xs > 0).mean(axis=1)),
                         ("<y>", np.concatenate([S[:, :, 1], S[:, :, 4]], 1).mean(axis=1)),
                         ("<z>", np.concatenate([S[:, :, 2], S[:, :, 5]], 1).mean(axis=1))):
        out[name] = (series.mean(), blocking_error(series))
    return out


if __name__ == "__main__":
    # ------------------------------------------------------------------ the scan
    for d, nb in scan_order(D_LIST, D_START):
        if os.path.exists(fname(d)):
            print(f"d = {d:.2f}: already saved, skipping")
            continue
        theta0 = THETA_COLD if nb is None else np.load(fname(nb))["theta_opt"]
        r = run_one(d, theta0, cold=(nb is None))
        np.savez(fname(d), **r)                          # save THIS d immediately
        write_summary(load_all(D_LIST))
        start = "cold" if nb is None else f"warm from d = {nb:.2f}"
        print(f"d = {d:.2f} ({start}): {r['n_iter']:2d} iterations, "
              f"converged = {r['converged']}, theta_opt = {np.round(r['theta_opt'], 3)}, "
              f"E = {r['E']:+.5f} +/- {r['E_err']:.5f}  ({r['seconds']:.0f} s)", flush=True)

    rows = load_all(D_LIST)
    d = np.array([float(r["d"]) for r in rows])
    E = np.array([float(r["E"]) for r in rows])
    dE = np.array([float(r["E_err"]) for r in rows])
    TH = np.array([r["theta_opt"] for r in rows])
    V = np.array([float(r["var"]) for r in rows])

    # ------------------------------------------------------------------ validation
    print("\n=== Checks ===")
    i14 = np.argmin(abs(d - 1.4))
    print(f"(variational) d = 1.4: E = {E[i14]:+.5f} +/- {dE[i14]:.5f}, exact {E_EXACT_14} -> "
          f"{'ABOVE exact, OK' if E[i14] > E_EXACT_14 else 'BELOW EXACT -- BUG'}")
    i4 = np.argmin(abs(d - 4.0))
    print(f"(large d)     d = 4.0: E = {E[i4]:+.5f} +/- {dE[i4]:.5f}, theta1 = {TH[i4, 0]:.4f} "
          f"(two separate H atoms: E -> -1, theta1 -> 1)")
    i_min = np.argmin(E)
    print(f"(rough look)  lowest E at d = {d[i_min]:.2f}: {E[i_min]:+.5f};  "
          f"rough well depth -1 - E_min = {-1 - E[i_min]:.4f} Hartree")
    sym = symmetry_check(TH[i14], 1.4)
    for k, (m, e) in sym.items():
        target = 0.5 if k == "P(x>0)" else 0.0
        print(f"(symmetry)    d = 1.4: {k:7s} = {m:+.5f} +/- {e:.5f}  "
              f"(expect {target}, pull {(m - target) / e:+.1f} sigma)")

    # ------------------------------------------------------------------ figure
    BLUE, ORANGE, AQUA, INK, GREY = "#257de0", "#f47230", "#00b894", "#222222", "#9c9c9c"
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.3))

    ax = axs[0]
    ax.errorbar(d, E, yerr=dE, fmt="o", color=BLUE, ms=5, capsize=2, label="VMC (optimised $\\theta$)")
    ax.axhline(-1, color=INK, lw=1, ls="--")
    ax.text(1.9, -0.990, r"two H atoms: $2E_\mathrm{H} = -1$", color=INK)
    ax.text(0.97, 0.03, "error bars (< 0.0005) are\nsmaller than the markers",
            transform=ax.transAxes, ha="right", va="bottom", color=GREY, fontsize=9)
    ax.plot(1.4, E_EXACT_14, "*", color=ORANGE, ms=12, label="exact at $d = 1.4$")
    ax.set_xlabel(r"bond length $d$ (Bohr)")
    ax.set_ylabel(r"$\langle H\rangle$ (Hartree)")
    ax.set_title("(a) Bond-energy curve")
    ax.legend(frameon=False, loc="upper right")

    ax = axs[1]
    ax.plot(d, TH[:, 0], "o-", color=BLUE, lw=1.5)
    ax.axhline(1, color=GREY, ls=":", lw=1)
    ax.set_xlabel(r"$d$ (Bohr)")
    ax.set_ylabel(r"$\theta_1$")
    ax.set_title(r"(b) Orbital decay $\theta_1$ (H atom: 1)")

    ax = axs[2]
    ax.plot(d, TH[:, 1], "o-", color=ORANGE, lw=1.5, label=r"$\theta_2$")
    ax.plot(d, TH[:, 1] / TH[:, 2], "s-", color=AQUA, lw=1.5, label=r"$\theta_2/\theta_3$")
    ax.set_xlabel(r"$d$ (Bohr)")
    ax.set_ylabel("Jastrow parameters")
    ax.set_title(r"(c) Jastrow: $\theta_2$ and $\theta_2/\theta_3$")
    ax.legend(frameon=False)

    for a in axs:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig("fig_h2_scan.png", dpi=150)
    print("\nsaved fig_h2_scan.png, h2_scan_summary.txt and scan_results/*.npz")
