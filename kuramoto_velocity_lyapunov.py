"""Sweep conduction velocity for the deterministic kuramotoPureEdge.py model.

Dependencies: python3 -m pip install numpy matplotlib numba
Usage: python3 kuramoto_velocity_lyapunov.py --connectome connectome_219.npz

The sweep uses the same weighted forward-Euler phase equation as the original
script. It computes the tangent dynamics directly and skips the original GIFs
and order-parameter plots.
"""

import argparse
import csv
from pathlib import Path

import matplotlib
import numpy as np
from numba import njit

matplotlib.use("Agg")
import matplotlib.pyplot as plt


DT = 0.002
T_END = 50.0
T_DISCARD = 20.0
COUPLING = 45.0
SEED = 42
RENORMALIZE_EVERY = 1.0  # seconds


def load_connectome(path):
    """Match the original symmetric adjacency and weight normalization."""
    with np.load(path) as data:
        n = int(data["n_vertices"])
        edges = data["edges"]
        lengths = data["lengths"].reshape(-1)
        weights = (
            data["weights"].reshape(-1)
            if "weights" in data
            else np.ones(len(edges))
        )

    adjacency = np.zeros((n, n))
    length_matrix = np.zeros((n, n))
    for (i, j), weight, length in zip(edges, weights, lengths, strict=True):
        adjacency[i, j] = adjacency[j, i] = weight
        length_matrix[i, j] = length_matrix[j, i] = length

    mean_strength = adjacency.sum(axis=1).mean()
    if not np.isfinite(mean_strength) or mean_strength <= 0:
        raise ValueError("The connectome must have positive finite mean strength.")
    mean_degree = (adjacency > 0).sum(axis=1).mean()
    adjacency *= mean_degree / mean_strength

    receivers, senders = np.nonzero(adjacency)
    # Store incoming edges consecutively for each receiving node.
    offsets = np.r_[0, np.cumsum(np.bincount(receivers, minlength=n))]
    gains = (DT * COUPLING / n) * adjacency[receivers, senders]
    edge_lengths = length_matrix[receivers, senders]
    if not np.all(np.isfinite(edge_lengths) & (edge_lengths >= 0)):
        raise ValueError("Connected edges must have finite, nonnegative lengths.")
    return n, offsets, senders, gains, edge_lengths


@njit
def tangent_sweep_point(
    phases, past_tangent, omega_dt, offsets, senders, gains, delays,
    steps, discard_steps, renorm_steps, noise_std
):
    """Evolve a phase trajectory and the derivative of its Euler update."""
    phase_rows, n = phases.shape
    max_delay = phase_rows - 1
    # Negative-time tangent rows share one perturbation vector. Store only
    # nonnegative-time tangent rows in the ring buffer.
    tangent_rows = min(phase_rows, steps + 1)
    tangent = np.empty((tangent_rows, n))
    tangent[0] = past_tangent
    next_phase = np.empty(n)
    next_tangent = np.empty(n)
    log_growth = 0.0
    last_renorm = 0

    #adding constant noise parameter, before time loop begins
    np.random.seed(SEED+2)

    for step in range(steps):
        phase_row = (step + max_delay) % phase_rows
        tangent_row = step % tangent_rows

        for i in range(n):
            theta_i = phases[phase_row, i]
            delta_i = tangent[tangent_row, i]
            phase_increment = omega_dt[i]
            delta_increment = 0.0

            for edge in range(offsets[i], offsets[i + 1]):
                j = senders[edge]
                lag = delays[edge]
                delayed_phase_row = phase_row - lag
                if delayed_phase_row < 0:
                    delayed_phase_row += phase_rows
                difference = phases[delayed_phase_row, j] - theta_i

                if step < lag:
                    delayed_delta = past_tangent[j]
                else:
                    delayed_tangent_row = tangent_row - lag
                    if delayed_tangent_row < 0:
                        delayed_tangent_row += tangent_rows
                    delayed_delta = tangent[delayed_tangent_row, j]

                gain = gains[edge]
                phase_increment += gain * np.sin(difference)
                # D sin(theta_j^delay - theta_i) = cos(...) (delta_j^delay - delta_i).
                delta_increment += gain * np.cos(difference) * (delayed_delta - delta_i)

            next_phase[i] = theta_i + phase_increment
            next_tangent[i] = delta_i + delta_increment

        end_step = step + 1
        if noise_std > 0.0: 
            next_phase += noise_std*np.random.standard_normal(n)
        phases[(phase_row + 1) % phase_rows] = next_phase
        tangent[end_step % tangent_rows] = next_tangent

        if (
            end_step == discard_steps
            or end_step == steps
            or end_step - last_renorm == renorm_steps
        ):
            # Use the Euclidean norm of the whole discrete delay history,
            # including any initial-history rows still in the active window.
            past_rows = max(0, max_delay - end_step)
            active_rows = min(tangent_rows, end_step + 1)
            norm_squared = 0.0
            if past_rows:
                norm_squared += past_rows * np.dot(past_tangent, past_tangent)
            for row in range(active_rows):
                for i in range(n):
                    norm_squared += tangent[row, i] ** 2

            norm = np.sqrt(norm_squared)
            if not np.isfinite(norm) or norm == 0.0:
                raise ValueError("Tangent norm is zero or nonfinite.")
            if last_renorm >= discard_steps:
                log_growth += np.log(norm)

            if past_rows:
                past_tangent /= norm
            tangent[:active_rows] /= norm
            last_renorm = end_step

    return log_growth


def estimate_exponent(velocity, connectome, sigma=0.0):
    n, offsets, senders, gains, lengths = connectome
    delays = np.rint(lengths / velocity / DT).astype(np.int64)
    max_delay = int(delays.max(initial=0))
    steps = round(T_END / DT)
    discard_steps = round(T_DISCARD / DT)

    rng = np.random.default_rng(SEED)
    omega_dt = DT * rng.normal(loc=2 * np.pi * 10.0, scale=1.0, size=n)
    # Draw t=0 first and work backward. Overlapping initial-history times
    # then get identical phases at every velocity, even if max_delay differs.
    phases = rng.uniform(0, 2 * np.pi, size=(max_delay + 1, n))[::-1]
    past_tangent = np.random.default_rng(SEED + 1).standard_normal(n)
    past_tangent /= np.linalg.norm(past_tangent) * np.sqrt(max_delay + 1)

    log_growth = tangent_sweep_point(
        phases, past_tangent, omega_dt, offsets, senders, gains, delays,
        steps, discard_steps, round(RENORMALIZE_EVERY / DT), sigma*np.sqrt(DT)
    )
    return log_growth / ((steps - discard_steps) * DT), max_delay * DT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--connectome", type=Path, default=Path("connectome_219.npz"))
    parser.add_argument("--out-dir", type=Path, default=Path("velocity_lyapunov"))
    parser.add_argument("--sigma", type=float, default=0.0)
    args = parser.parse_args()

    connectome = load_connectome(args.connectome)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    # The 0.5 grid stops at 99.6. Add 100 as the requested upper endpoint.
    velocities = [tenths / 10 for tenths in range(1, 1000, 5)] + [100.0]
    exponents = []
    csv_path = args.out_dir / "lyapunov_vs_velocity_noise.csv"
    with csv_path.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["velocity", "max_delay_s", "lyapunov_exponent_per_s"])
        for index, velocity in enumerate(velocities, start=1):
            print(f"[{index}/{len(velocities)}] v={velocity:g}", end="  ", flush=True)
            exponent, max_delay = estimate_exponent(velocity, connectome, args.sigma)
            exponents.append(exponent)
            writer.writerow([velocity, max_delay, exponent])
            file.flush()
            print(f"lambda={exponent:+.6g} 1/s, max delay={max_delay:g} s", flush=True)

    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    ax.plot(velocities, exponents, ".-", markersize=3, linewidth=0.9)
    ax.axhline(0, color="0.35", linewidth=0.8, linestyle="--")
    ax.set(
        xlabel="Conduction velocity (edge-length units/s)",
        ylabel=r"Largest finite-time Lyapunov estimate (s$^{-1}$)",
        title=f"Kuramoto model, sigma={args.sigma:g}, {T_DISCARD:g}–{T_END:g} s",
    )
    ax.grid(alpha=0.25)
    plot_path = args.out_dir / "lyapunov_vs_velocity_noise.png"
    fig.savefig(plot_path, dpi=240)
    plt.close(fig)
    print(f"Saved {csv_path} and {plot_path}")


if __name__ == "__main__":
    main()
