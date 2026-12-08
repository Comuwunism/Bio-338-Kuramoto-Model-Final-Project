"""Sweep noise amplitude sigma for rich-club vs. peripheral noise without delays.

Computes finite-time Lyapunov exponents (FTLEs) across a range of noise levels
when conduction delays are set to zero, comparing two equal-budget noise
injections:
  1. Rich-club noise: noise applied only to the top 15% highest-strength nodes,
     scaled by 1 / sqrt(|R|).
  2. Peripheral noise: noise applied only to the remaining 85% of nodes,
     scaled by 1 / sqrt(|P|).
"""

import argparse
import csv
from pathlib import Path

import matplotlib
import numpy as np
from numba import njit

# Use non-interactive backend for headless batch runs and figure export.
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Defining a format_k for file name purposes.
def format_k(k_val):
    return f"{k_val:g}".replace(".", "p")

# Integration and Lyapunov estimation settings.
DT = 0.002               # Forward-Euler step size in seconds (2 ms).
T_END = 50.0             # Total simulation time in seconds.
T_DISCARD = 20.0         # Transient burn-in window (seconds) excluded from FTLE average.
COUPLING = 50.0          # Global coupling parameter K.
SEED = 42                # Base seed for reproducible initial conditions and noise.
RENORMALIZE_EVERY = 1.0  # Tangent-vector renormalization interval in seconds.
RICH_FRACTION = 0.15     # Fraction of nodes assigned to the rich-club group R.

# Format K for file naming purposes.
k_tag = format_k(COUPLING)

def load_connectome(path):
    """Load structural connectome, normalize weights, and build rich/peripheral masks."""
    with np.load(path) as data:
        n = int(data["n_vertices"])
        edges = data["edges"]
        weights = (
            data["weights"].reshape(-1)
            if "weights" in data
            else np.ones(len(edges))
        )

    # Construct symmetric N x N adjacency matrix W.
    adjacency = np.zeros((n, n))
    for (i, j), weight in zip(edges, weights, strict=True):
        adjacency[i, j] = adjacency[j, i] = weight

    # Rescale weights so mean weighted strength matches mean binary degree.
    mean_strength = adjacency.sum(axis=1).mean()
    if not np.isfinite(mean_strength) or mean_strength <= 0:
        raise ValueError("The connectome must have positive finite mean strength.")
    mean_degree = (adjacency > 0).sum(axis=1).mean()
    adjacency *= mean_degree / mean_strength

    # Partition nodes into rich-club (top 15% by strength) and peripheral (remaining 85%).
    strength = adjacency.sum(axis=1)
    n_rich = int(np.ceil(RICH_FRACTION * n))
    rich_idx = np.argsort(strength)[::-1][:n_rich]
    rich_mask = np.zeros(n, dtype=bool)
    rich_mask[rich_idx] = True
    periph_mask = ~rich_mask

    # Pack non-zero edges into flat index arrays for fast Numba iteration.
    receivers, senders = np.nonzero(adjacency)
    offsets = np.r_[0, np.cumsum(np.bincount(receivers, minlength=n))]
    gains = (DT * COUPLING / n) * adjacency[receivers, senders]

    return n, offsets, senders, gains, rich_mask, periph_mask


def build_group_sigmas(sigma_total, rich_mask, periph_mask):
    """Return per-node noise amplitudes for rich-club-only and peripheral-only noise.

    Dividing by sqrt(group_size) normalizes the total noise variance budget
    between the smaller rich-club set and the larger peripheral set.
    """
    n_rich = max(1, int(np.count_nonzero(rich_mask)))
    n_periph = max(1, int(np.count_nonzero(periph_mask)))

    sigma_rich = np.where(rich_mask, sigma_total / np.sqrt(n_rich), 0.0)
    sigma_periph = np.where(periph_mask, sigma_total / np.sqrt(n_periph), 0.0)
    return sigma_rich, sigma_periph


@njit
def tangent_step_no_delay(
    theta, tangent, omega_dt, offsets, senders, gains, noise_std_vec,
    steps, discard_steps, renorm_steps
):
    """Evolve noisy delay-free phases and the linearized tangent perturbation vector.

    Because additive noise sigma_i * sqrt(dt) * xi_i does not depend on theta,
    its derivative with respect to theta is zero; the tangent dynamics follow the
    deterministic Jacobian evaluated along the noisy trajectory.
    """
    n = theta.shape[0]
    next_theta = np.empty(n)
    next_tangent = np.empty(n)
    log_growth = 0.0
    last_renorm = 0

    # Fix RNG seed prior to the time loop (Common Random Numbers) so different
    # noise levels experience comparable stochastic realizations.
    np.random.seed(SEED + 2)

    for step in range(steps):
        for i in range(n):
            theta_i = theta[i]
            delta_i = tangent[i]
            phase_inc = omega_dt[i]
            delta_inc = 0.0

            # Sum instantaneous coupling across all incoming neighbors j -> i.
            for edge in range(offsets[i], offsets[i + 1]):
                j = senders[edge]
                diff = theta[j] - theta_i
                gain = gains[edge]
                phase_inc += gain * np.sin(diff)
                delta_inc += gain * np.cos(diff) * (tangent[j] - delta_i)

            next_theta[i] = theta_i + phase_inc
            next_tangent[i] = delta_i + delta_inc

        # Inject Euler-Maruyama Gaussian noise per oscillator using noise_std_vec[i].
        for i in range(n):
            if noise_std_vec[i] > 0.0:
                next_theta[i] += noise_std_vec[i] * np.random.standard_normal()

        theta[:] = next_theta
        tangent[:] = next_tangent

        end_step = step + 1
        if (
            end_step == discard_steps
            or end_step == steps
            or end_step - last_renorm == renorm_steps
        ):
            norm = np.linalg.norm(tangent)
            if not np.isfinite(norm) or norm == 0.0:
                raise ValueError("Tangent norm is zero or nonfinite.")

            # Accumulate log growth only after discarding the initial transient.
            if last_renorm >= discard_steps:
                log_growth += np.log(norm)

            # Rescale tangent vector back to unit length to prevent under/overflow.
            tangent /= norm
            last_renorm = end_step

    return log_growth


def estimate_exponent_for_noise_vec(sigma_vec, connectome):
    """Run one simulation for a given per-node noise vector sigma_vec and return FTLE (1/s)."""
    n, offsets, senders, gains, _, _ = connectome
    steps = round(T_END / DT)
    discard_steps = round(T_DISCARD / DT)

    # Draw natural frequencies and initial phases identically across sweep points.
    rng = np.random.default_rng(SEED)
    omega_dt = DT * rng.normal(loc=2 * np.pi * 10.0, scale=1.0, size=n)
    theta = rng.uniform(0, 2 * np.pi, size=n)

    # Initialize a unit-norm tangent vector from an independent seed.
    tangent = np.random.default_rng(SEED + 1).standard_normal(n)
    tangent /= np.linalg.norm(tangent)

    noise_std_vec = sigma_vec * np.sqrt(DT)
    log_growth = tangent_step_no_delay(
        theta, tangent, omega_dt, offsets, senders, gains, noise_std_vec,
        steps, discard_steps, round(RENORMALIZE_EVERY / DT)
    )
    measured_time = (steps - discard_steps) * DT
    return log_growth / measured_time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--connectome", type=Path, default=Path("connectome_219.npz"))
    parser.add_argument("--out-dir", type=Path, default=Path("noise_group_lyapunov"))
    parser.add_argument("--sigma-max", type=float, default=15.0)
    parser.add_argument("--num-points", type=int, default=50)
    args = parser.parse_args()

    connectome = load_connectome(args.connectome)
    _, _, _, _, rich_mask, periph_mask = connectome
    args.out_dir.mkdir(parents=True, exist_ok=True)

    sigmas = np.linspace(0.0, args.sigma_max, args.num_points)
    rich_exponents = []
    periph_exponents = []

    csv_path = args.out_dir / f"lyapunov_rich_vs_periph_noise_K{k_tag}.csv"
    with csv_path.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([
            "sigma_total",
            "lyapunov_rich_noise_per_s",
            "lyapunov_periph_noise_per_s",
        ])

        for idx, sigma_total in enumerate(sigmas, start=1):
            sigma_rich, sigma_periph = build_group_sigmas(
                sigma_total, rich_mask, periph_mask
            )
            lam_rich = estimate_exponent_for_noise_vec(sigma_rich, connectome)
            lam_periph = estimate_exponent_for_noise_vec(sigma_periph, connectome)

            rich_exponents.append(lam_rich)
            periph_exponents.append(lam_periph)
            writer.writerow([sigma_total, lam_rich, lam_periph])
            file.flush()

            print(
                f"[{idx}/{len(sigmas)}] sigma={sigma_total:g} | "
                f"rich={lam_rich:+.6g} 1/s | periph={lam_periph:+.6g} 1/s",
                flush=True,
            )

    fig, ax = plt.subplots(figsize=(8.5, 4.8), layout="constrained")
    ax.plot(sigmas, rich_exponents, ".-", markersize=3.5, linewidth=1.2, label="Rich-Club Noise")
    ax.plot(sigmas, periph_exponents, ".-", markersize=3.5, linewidth=1.2, label="Peripheral Noise")
    ax.axhline(0, color="0.35", linewidth=0.8, linestyle="--")
    ax.set(
        xlabel=r"Noise amplitude $\sigma$",
        ylabel=r"Largest finite-time Lyapunov estimate (s$^{-1}$)",
        title=f"Delay-free Kuramoto FTLE by Noise Target ($K={COUPLING:g}$, {T_DISCARD:g}–{T_END:g} s)",
    )
    ax.grid(alpha=0.25)
    ax.legend()

    plot_path = args.out_dir / f"lyapunov_rich_vs_periph_noise_K{k_tag}.png"
    fig.savefig(plot_path, dpi=240)
    plt.close(fig)
    print(f"Saved {csv_path} and {plot_path}")


if __name__ == "__main__":
    main()