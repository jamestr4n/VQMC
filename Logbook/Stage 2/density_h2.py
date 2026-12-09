"""
density_h2.py  -  Stage 3, step 4 (Wed 9 Dec): electron density of H2 at several bond lengths.

For each d we sample |psi|^2 with Metropolis at the optimised theta from the step-3 scan,
put BOTH electrons' (x, y) positions into one 2D histogram (z is integrated out),
and draw a 4-panel figure with the nuclei marked. A second figure shows a cut
along the bond axis, which makes the build-up of charge between the nuclei easy to see.

This file is self-contained (it has its own small log-psi and Metropolis loop), so it
runs on its own. If you'd rather, swap `log_psi` and `sample` for the functions
in your h2_physics.py / vqmc_core.py: the physics is identical.

Run:  python density_h2.py      (writes fig_h2_density.png, fig_h2_density_axis.png)
"""
import numpy as np
import matplotlib.pyplot as plt

# Optimised theta = (theta1, theta2, theta3) from the step-3 scan table
THETA = {
    0.8: (1.385, 0.464, 1.54),
    1.4: (1.175, 0.440, 4.56),
    2.5: (1.016, 0.519, 6.88),
    4.0: (0.991, 0.695, 6.23),
}

N_WALKERS = 2000
N_BURN = 1000
N_STEPS = 6000
THIN = 10          # keep every 10th step, so the samples are close to independent
STEP = 0.6         # Metropolis step (same as step 2/3, acceptance ~ 0.45)


def log_psi(R, theta, d):
    """R has shape (n_walkers, 6): (x1, y1, z1, x2, y2, z2). Nuclei at (-d/2,0,0), (+d/2,0,0)."""
    t1, t2, t3 = theta
    q1 = np.array([-d / 2, 0.0, 0.0])
    q2 = np.array([+d / 2, 0.0, 0.0])
    r1, r2 = R[:, :3], R[:, 3:]
    r1q1 = np.linalg.norm(r1 - q1, axis=1)
    r1q2 = np.linalg.norm(r1 - q2, axis=1)
    r2q1 = np.linalg.norm(r2 - q1, axis=1)
    r2q2 = np.linalg.norm(r2 - q2, axis=1)
    r12 = np.linalg.norm(r1 - r2, axis=1)
    S_A = r1q1 + r2q2           # electron 1 on nucleus 1, electron 2 on nucleus 2
    S_B = r1q2 + r2q1           # swapped
    log_orb = np.logaddexp(-t1 * S_A, -t1 * S_B)      # log(A + B), safe from underflow
    return log_orb - t2 / (1 + t3 * r12)


def free_atoms(d, n, seed):
    """Reference: two separate, undistorted H atoms (1s, exponent 1) at the same nuclei.
    Exact sampling: |r - q| ~ Gamma(3, 1/2) for a 1s density e^{-2r}, random direction."""
    rng = np.random.default_rng(seed)
    r = rng.gamma(3.0, 0.5, size=n)
    v = rng.normal(size=(n, 3))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    pos = r[:, None] * v
    pos[: n // 2, 0] -= d / 2          # half the electrons on nucleus 1
    pos[n // 2:, 0] += d / 2           # half on nucleus 2
    return pos


def axis_cut(pos, x_edges, d):
    """Density along the bond axis, from electrons in a thin tube |y|, |z| < 0.2."""
    tube = (np.abs(pos[:, 1]) < 0.2) & (np.abs(pos[:, 2]) < 0.2)
    h1, xe = np.histogram(pos[tube, 0], bins=x_edges)
    n_axis = 2 * h1 / (len(pos) * (xe[1] - xe[0]) * 0.4 * 0.4)    # per unit volume
    xc = 0.5 * (xe[1:] + xe[:-1])
    mid = n_axis[np.abs(xc) < 0.15].mean()                        # bond midpoint
    nuc = n_axis[np.abs(np.abs(xc) - d / 2) < 0.15].mean()        # at a nucleus
    return xc, n_axis, mid / nuc


def sample(theta, d, seed):
    """Metropolis sampling of |psi|^2. Returns all kept electron positions, shape (M, 3)."""
    rng = np.random.default_rng(seed)
    # start each electron near a random nucleus
    R = rng.normal(scale=0.7, size=(N_WALKERS, 6))
    R[:, 0] += rng.choice([-d / 2, d / 2], N_WALKERS)
    R[:, 3] += rng.choice([-d / 2, d / 2], N_WALKERS)
    lp = log_psi(R, theta, d)
    kept, n_acc = [], 0
    for step in range(N_BURN + N_STEPS):
        R_new = R + STEP * rng.uniform(-1, 1, size=R.shape)
        lp_new = log_psi(R_new, theta, d)
        # accept with probability |psi_new|^2 / |psi_old|^2 = exp(2 (lp_new - lp))
        accept = np.log(rng.random(N_WALKERS)) < 2 * (lp_new - lp)
        R[accept], lp[accept] = R_new[accept], lp_new[accept]
        if step >= N_BURN:
            n_acc += accept.sum()
            if (step - N_BURN) % THIN == 0:
                kept.append(R[:, :3].copy())     # electron 1
                kept.append(R[:, 3:].copy())     # electron 2
    acc_rate = n_acc / (N_STEPS * N_WALKERS)
    return np.concatenate(kept), acc_rate


if __name__ == "__main__":
    XLIM, YLIM, NBIN_X, NBIN_Y = 4.5, 2.5, 180, 100
    x_edges = np.linspace(-XLIM, XLIM, NBIN_X + 1)
    y_edges = np.linspace(-YLIM, YLIM, NBIN_Y + 1)
    bin_area = (x_edges[1] - x_edges[0]) * (y_edges[1] - y_edges[0])

    results = {}
    for i, (d, theta) in enumerate(THETA.items()):
        pos, acc = sample(theta, d, seed=100 + i)
        n_elec_samples = len(pos)
        # 2D density n(x, y) = integral over z, normalised so it integrates to 2 electrons
        H, _, _ = np.histogram2d(pos[:, 0], pos[:, 1], bins=[x_edges, y_edges])
        n_xy = 2 * H / (n_elec_samples * bin_area)
        # 1D cut along the bond axis, for the molecule and for two free atoms
        xc, n_axis, ratio = axis_cut(pos, x_edges, d)
        _, n_free, ratio_free = axis_cut(free_atoms(d, n_elec_samples, seed=200 + i), x_edges, d)
        # symmetry check: fraction of electron samples with x > 0 should be 1/2
        frac = np.mean(pos[:, 0] > 0)
        results[d] = dict(n_xy=n_xy, xc=xc, n_axis=n_axis, n_free=n_free)
        print(f"d={d:.1f}: acceptance {acc:.2f}, {n_elec_samples} electron samples, "
              f"P(x>0) = {frac:.4f};  density at bond midpoint: molecule "
              f"{n_axis[np.abs(xc) < 0.15].mean():.4f}, two free atoms "
              f"{n_free[np.abs(xc) < 0.15].mean():.4f} bohr^-3")

    # ---------- Figure 1: 4-panel density ----------
    fig, axes = plt.subplots(2, 2, figsize=(9, 5.6), constrained_layout=True)
    for ax, d in zip(axes.flat, THETA):
        n = results[d]["n_xy"]
        im = ax.imshow(n.T, origin="lower", extent=[-XLIM, XLIM, -YLIM, YLIM],
                       cmap="Blues", aspect="equal", vmin=0)
        ax.plot([-d / 2, d / 2], [0, 0], "o", ms=6, mfc="#f47230", mec="white", mew=1.2,
                label="nuclei")
        ax.set_title(fr"$d = {d}$ bohr", fontsize=11)
        ax.set_xlabel("x (bohr)")
        ax.set_ylabel("y (bohr)")
        cb = fig.colorbar(im, ax=ax, shrink=0.85)
        cb.set_label(r"$n(x,y)$  (bohr$^{-2}$)", fontsize=9)
    axes.flat[0].legend(loc="upper left", fontsize=8, frameon=False, labelcolor="#333333")
    fig.suptitle(r"H$_2$ electron density (both electrons, integrated over $z$)", fontsize=12)
    fig.savefig("fig_h2_density.png", dpi=200)
    print("saved fig_h2_density.png")

    # ---------- Figure 2: density along the bond axis ----------
    colours = ["#257de0", "#f47230", "#00b894", "#6a4ce2"]
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for (d, c) in zip(THETA, colours):
        r = results[d]
        ax.plot(r["xc"], r["n_axis"], color=c, lw=1.8, label=fr"$d={d}$")
        ax.plot([-d / 2, d / 2], [0, 0], "|", color=c, ms=14, mew=2)
    ax.plot(results[1.4]["xc"], results[1.4]["n_free"], color="#8a8a8a", lw=1.4, ls="--",
            label="two free H atoms, $d=1.4$")
    ax.set_xlabel("x along the bond (bohr)")
    ax.set_ylabel(r"$n(x, 0, 0)$  (bohr$^{-3}$)")
    ax.set_xlim(-XLIM, XLIM)
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, fontsize=9, title="nuclei marked by ticks", title_fontsize=8)
    ax.grid(color="#e7e7e7", lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig("fig_h2_density_axis.png", dpi=200)
    print("saved fig_h2_density_axis.png")
