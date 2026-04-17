"""
Matplotlib-based plots matching the Julia CairoMakie figures.
"""

import os
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401


matplotlib.rcParams.update(
    {
        "font.size": 10,
        "axes.labelsize": 10,
        "axes.titlesize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "lines.linewidth": 1.0,
        "figure.dpi": 150,
    }
)

COLOR_ODE = "royalblue"
COLOR_SDE = "crimson"
COLOR_SDE_X23 = "teal"
COLOR_PRIOR = "royalblue"
COLOR_POSTERIOR = "darkorange"
COLOR_OBS = "dimgrey"
COLOR_TRUTH = "black"
COLOR_ENSEMBLE = "steelblue"
SIGMA_ALPHAS = [0.4, 0.65, 0.9]


def plot_attractor(traj, ax=None):
    # traj shape: (N, 3)
    if ax is None:
        fig = plt.figure(figsize=(5, 4))
        ax = fig.add_subplot(111, projection="3d")
    else:
        fig = ax.get_figure()

    n = len(traj)
    # colour by time index for depth cue
    colors = plt.cm.viridis(np.linspace(0, 1, n))
    for i in range(0, n - 1, max(1, n // 5000)):
        ax.plot(
            traj[i: i + 2, 0],
            traj[i: i + 2, 1],
            traj[i: i + 2, 2],
            color=colors[i],
            alpha=0.5,
            lw=0.4,
        )
    ax.set_xlabel(r"$x_1$ (log velocity)")
    ax.set_ylabel(r"$x_2$ (log normal stress)")
    ax.set_zlabel(r"$x_3$ (state var.)")
    ax.set_title("Strange attractor")
    return fig, ax


def plot_lyapunov_convergence(lambdas_history, t_history, ax=None):
    # lambdas_history: (n_steps, 3), t_history: (n_steps,)
    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 3))
    else:
        fig = ax.get_figure()

    colors = [COLOR_SDE, COLOR_ODE, COLOR_SDE_X23]
    labels = [r"$\lambda_1$", r"$\lambda_2$", r"$\lambda_3$"]
    for i in range(3):
        ax.plot(t_history, lambdas_history[:, i], color=colors[i], label=labels[i])
    ax.axhline(0, color="k", lw=0.6, ls="--")
    ax.set_xlabel("Time")
    ax.set_ylabel(r"$\lambda$ (running mean)")
    ax.set_title("Lyapunov spectrum convergence")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    return fig, ax


def plot_correlation_dimension(logC, logeps, slope_region, ax=None):
    if ax is None:
        fig, ax = plt.subplots(figsize=(5, 4))
    else:
        fig = ax.get_figure()

    ax.scatter(logeps, logC, s=12, color=COLOR_ODE, label="C(ε)")

    # highlight scaling region
    if isinstance(slope_region, slice):
        idx = np.arange(*slope_region.indices(len(logeps)))
    else:
        idx = np.asarray(slope_region)

    if len(idx) >= 2:
        x_reg = logeps[idx]
        y_reg = logC[idx]
        p = np.polyfit(x_reg, y_reg, 1)
        ax.plot(
            x_reg, np.polyval(p, x_reg),
            color=COLOR_SDE, lw=1.5, label=f"slope = {p[0]:.2f}",
        )
        ax.scatter(x_reg, y_reg, s=20, color=COLOR_SDE, zorder=5)

    ax.set_xlabel(r"$\log_{10}\, \varepsilon$")
    ax.set_ylabel(r"$\log_{10}\, C(\varepsilon)$")
    ax.set_title("Correlation dimension")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig, ax


def plot_sde_ensemble_spread(t, spread_history_dict, sigma_vals, ax=None):
    # spread_history_dict: {sigma: spread_array}
    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 3))
    else:
        fig = ax.get_figure()

    colors = [COLOR_ODE, COLOR_SDE, COLOR_SDE_X23]
    for i, sigma in enumerate(sigma_vals):
        if sigma in spread_history_dict:
            ax.semilogy(
                t, spread_history_dict[sigma],
                color=colors[i % len(colors)],
                alpha=SIGMA_ALPHAS[i % len(SIGMA_ALPHAS)],
                label=f"σ={sigma}",
            )
    ax.set_xlabel("Time")
    ax.set_ylabel(r"Ensemble spread $\sigma(x_1)$")
    ax.set_title("SDE ensemble divergence")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig, ax


def plot_da_timeseries(t_obs, y_obs, x_true, post_mean, post_std, ax=None):
    # all arrays indexed by observation number
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 3))
    else:
        fig = ax.get_figure()

    ax.plot(t_obs, x_true[:, 0], color=COLOR_TRUTH, lw=1.0, label="Truth")
    ax.scatter(t_obs, y_obs, color=COLOR_OBS, s=8, zorder=5, label="Obs")
    ax.plot(t_obs, post_mean[:, 0], color=COLOR_POSTERIOR, lw=1.0, label="Posterior mean")
    ax.fill_between(
        t_obs,
        post_mean[:, 0] - post_std[:, 0],
        post_mean[:, 0] + post_std[:, 0],
        color=COLOR_POSTERIOR, alpha=0.3, label=r"±1σ",
    )
    ax.set_xlabel("Time")
    ax.set_ylabel(r"$x_1$")
    ax.set_title("Filter vs truth")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig, ax


def plot_bifurcation(kp_flat, max_flat, ax=None):
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 4))
    else:
        fig = ax.get_figure()

    ax.scatter(kp_flat, max_flat, s=0.5, color=COLOR_ODE, alpha=0.4, rasterized=True)
    ax.set_xlabel(r"$\kappa'$")
    ax.set_ylabel(r"$x_1$ local maxima")
    ax.set_title("Bifurcation diagram")
    fig.tight_layout()
    return fig, ax


def plot_rmse_vs_interval(dt_obs_vals, rmse_vals, ax=None):
    if ax is None:
        fig, ax = plt.subplots(figsize=(5, 3))
    else:
        fig = ax.get_figure()

    mask = np.isfinite(rmse_vals)
    ax.semilogx(
        np.array(dt_obs_vals)[mask],
        np.array(rmse_vals)[mask],
        "o-", color=COLOR_ODE, lw=1.5,
    )
    ax.set_xlabel(r"Observation interval $\Delta t_{\rm obs}$")
    ax.set_ylabel("RMSE  " + r"$x_1$")
    ax.set_title("Filter skill vs observation interval")
    ax.set_xticks(dt_obs_vals)
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    fig.tight_layout()
    return fig, ax


def make_all_figures(data_dir, fig_dir):
    os.makedirs(fig_dir, exist_ok=True)

    # --- deterministic ---
    det_path = os.path.join(data_dir, "deterministic.npz")
    if os.path.exists(det_path):
        d = np.load(det_path, allow_pickle=True)
        traj = d["x"]
        fig, _ = plot_attractor(traj)
        fig.savefig(os.path.join(fig_dir, "attractor.png"), dpi=150)
        plt.close(fig)

        lam_hist = d["lambda_history"]
        t_hist = d["t_history"]
        fig, _ = plot_lyapunov_convergence(lam_hist, t_hist)
        fig.savefig(os.path.join(fig_dir, "lyapunov_convergence.png"), dpi=150)
        plt.close(fig)

        logC = d["logC_tw"]
        logeps = d["logeps_tw"]
        sr_idx = d["slope_region_tw"]
        sr = slice(int(sr_idx[0]), int(sr_idx[-1]) + 1) if len(sr_idx) > 0 else slice(0, 1)
        fig, _ = plot_correlation_dimension(logC, logeps, sr)
        fig.savefig(os.path.join(fig_dir, "correlation_dim.png"), dpi=150)
        plt.close(fig)
        print("Saved attractor / lyapunov / correlation_dim figures")

    # --- SDE ---
    sde_path = os.path.join(data_dir, "sde_ensembles.npz")
    if os.path.exists(sde_path):
        s = np.load(sde_path, allow_pickle=True)
        sigma_vals = list(s["sigma_vals"])
        for noise_label in ["x1", "x23"]:
            spread_dict = {}
            t_div_ref = None
            for sigma in sigma_vals:
                key = f"casex1_sigma{sigma:.4f}" if noise_label == "x1" else f"casex23_sigma{sigma:.4f}"
                key_hist = f"{key}_spread_history"
                key_t = f"{key}_t_div"
                if key_hist in s:
                    spread_dict[sigma] = s[key_hist]
                    if t_div_ref is None:
                        t_div_ref = s[key_t]
            if spread_dict and t_div_ref is not None:
                fig, _ = plot_sde_ensemble_spread(t_div_ref, spread_dict, sigma_vals)
                fig.savefig(
                    os.path.join(fig_dir, f"sde_spread_{noise_label}.png"), dpi=150
                )
                plt.close(fig)
        print("Saved SDE spread figures")

    # --- DA ---
    for case_label, fname in [
        ("det", "enkf_det.npz"),
        ("sde_x1", "enkf_sde.npz"),
        ("sde_x23", "enkf_sde_x23.npz"),
    ]:
        da_path = os.path.join(data_dir, fname)
        if os.path.exists(da_path):
            da_d = np.load(da_path)
            t_obs = da_d["t_obs"]
            y_obs = da_d["y_obs"]
            x_true = da_d["x_true_obs"]
            post_mean = da_d["post_mean"]
            post_spread = da_d["post_spread"]
            fig, _ = plot_da_timeseries(t_obs, y_obs, x_true, post_mean, post_spread)
            fig.savefig(os.path.join(fig_dir, f"da_{case_label}.png"), dpi=150)
            plt.close(fig)
    print("Saved DA timeseries figures")

    # --- bifurcation ---
    bif_path = os.path.join(data_dir, "bifurcation.npz")
    if os.path.exists(bif_path):
        b = np.load(bif_path)
        fig, _ = plot_bifurcation(b["kp_flat"], b["max_flat"])
        fig.savefig(os.path.join(fig_dir, "bifurcation.png"), dpi=150)
        plt.close(fig)
        print("Saved bifurcation figure")

    # --- interval sensitivity ---
    int_path = os.path.join(data_dir, "enkf_interval_sensitivity.npz")
    if os.path.exists(int_path):
        iv = np.load(int_path)
        fig, _ = plot_rmse_vs_interval(iv["dt_obs_vals"], iv["rmse_vals"])
        fig.savefig(os.path.join(fig_dir, "rmse_vs_interval.png"), dpi=150)
        plt.close(fig)
        print("Saved interval sensitivity figure")

    print(f"All figures written to {fig_dir}")
