"""Sweep conduction velocity and Wiener noise in the kuramotoPureEdgev2 model.

Requires Python 3.10+, NumPy, Matplotlib, and Numba.
Run with connectome_219.npz in the current directory or pass --connectome.
Edge lengths are in mm. Conduction velocities, including CLI bounds, are in m/s.
The sigma values are total noise amplitudes, distributed as sigma/sqrt(M)
over the M nodes selected by --noise-group.
"""

import argparse
import csv
from pathlib import Path

import matplotlib
import numpy as np
from numba import njit

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter


DT = 0.002
T_END = 100.0
T_DISCARD = 20.0
STATE_SEED = 42
FIRST_NOISE_SEED = 100
RENORMALIZE_EVERY = 1.0


def load_connectome(path):
    """Load the weighted network, millimeter lengths, and rich-club mask."""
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

    rich_mask = np.zeros(n, dtype=bool)
    rich_nodes = np.argsort(adjacency.sum(axis=1))[::-1][:int(np.ceil(0.15 * n))]
    rich_mask[rich_nodes] = True

    receivers, senders = np.nonzero(adjacency)
    # Store incoming edges consecutively for each receiving node.
    offsets = np.r_[0, np.cumsum(np.bincount(receivers, minlength=n))]
    edge_weights = adjacency[receivers, senders]
    edge_lengths = length_matrix[receivers, senders]
    if not np.all(np.isfinite(edge_lengths) & (edge_lengths >= 0)):
        raise ValueError("Connected edges must have finite, nonnegative lengths.")
    return n, offsets, senders, edge_weights, edge_lengths, rich_mask


@njit
def simulate(
    phases, past_tangent, omega_dt, offsets, senders, gains, delays,
    noise_std, noise_seed, steps, discard_steps, renorm_steps,
):
    """Evolve the Euler--Maruyama trajectory and its same-noise tangent."""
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
    sum_global_r = 0.0
    has_noise = np.any(noise_std > 0)
    np.random.seed(noise_seed)
    last_renorm = 0

    for step in range(steps):
        phase_row = (step + max_delay) % phase_rows
        tangent_row = step % tangent_rows

        cosine_sum = 0.0
        sine_sum = 0.0
        record = step >= discard_steps
        for i in range(n):
            theta_i = phases[phase_row, i]
            if record:
                cosine_sum += np.cos(theta_i)
                sine_sum += np.sin(theta_i)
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

        if record:
            sum_global_r += np.sqrt(cosine_sum ** 2 + sine_sum ** 2) / n

        if has_noise:
            # Additive noise changes the phase trajectory. The tangent map
            # differentiates that update with the noise realization held fixed.
            next_phase += noise_std * np.random.standard_normal(n)

        end_step = step + 1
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
                for i in range(n):
                    norm_squared += past_rows * past_tangent[i] ** 2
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

    measured_steps = steps - discard_steps
    return sum_global_r / measured_steps, log_growth / (measured_steps * DT)


def initial_conditions(n, max_delay):
    rng = np.random.default_rng(STATE_SEED)
    omega_dt = DT * rng.normal(2 * np.pi * 10, 1.0, n)
    # Draw t=0 first so all velocities share the same initial phase and
    # overlapping prehistory despite having different delay horizons.
    phases = rng.uniform(0, 2 * np.pi, size=(max_delay + 1, n))[::-1].copy()
    tangent = np.random.default_rng(STATE_SEED + 1).standard_normal(n)
    tangent /= np.linalg.norm(tangent) * np.sqrt(max_delay + 1)
    return phases, tangent, omega_dt


def save_figures(out_dir, velocities, sigmas, mean_r, mean_exponent, exponent_sd, args):
    log_v = np.log(velocities)
    half_step = (log_v[1] - log_v[0]) / 2
    velocity_edges = np.exp(np.r_[log_v - half_step, log_v[-1] + half_step])
    sigma_edges = np.arange(len(sigmas) + 1) - 0.5
    subtitle = (
        fr"$\lambda={args.coupling:g}$, $\gamma={args.gamma:g}$"
        f" | {args.noise_group.capitalize()} nodes | {T_DISCARD:g}–{T_END:g} s"
    )

    fig, ax = plt.subplots(figsize=(7.2, 4.1), layout="constrained")
    mesh = ax.pcolormesh(
        velocity_edges, sigma_edges, mean_r,
        cmap="viridis", vmin=0.0, vmax=1.0, shading="flat",
    )
    ax.set_yticks(np.arange(len(sigmas)), [f"{sigma:g}" for sigma in sigmas])
    ax.set_ylabel(r"Total noise amplitude $\sigma_{\mathrm{total}}$")
    ax.set_title(subtitle, loc="left", fontsize=10)
    fig.colorbar(mesh, ax=ax, label=r"Mean global order parameter $\langle R\rangle$")

    lyap_fig, lyap_ax = plt.subplots(figsize=(7.2, 4.1), layout="constrained")
    colors = plt.get_cmap("plasma")(np.linspace(0.08, 0.78, len(sigmas)))
    for index, (sigma, color) in enumerate(zip(sigmas, colors)):
        mean = mean_exponent[index]
        sd = exponent_sd[index]
        lyap_ax.plot(velocities, mean, color=color, linewidth=1.2, label=f"{sigma:g}")
        if sigma > 0 and args.repeats > 1:
            lyap_ax.fill_between(velocities, mean - sd, mean + sd, color=color, alpha=0.13)
    lyap_ax.axhline(0, color="0.55", linewidth=0.65, zorder=1)
    lyap_ax.grid(axis="y", alpha=0.2)
    lyap_ax.set_ylabel(r"Finite-time Lyapunov estimate (s$^{-1}$)")
    lyap_ax.set_title(subtitle, loc="left", fontsize=10)
    lyap_ax.legend(title=r"$\sigma_{\mathrm{total}}$", frameon=False, ncol=2)

    for figure, axis, name in (
        (fig, ax, "synchronization_heatmap"),
        (lyap_fig, lyap_ax, "lyapunov_vs_velocity"),
    ):
        axis.set_xscale("log")
        axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
        axis.set_xlabel(r"Conduction velocity $v$ (m/s)")
        axis.spines[["top", "right"]].set_visible(False)
        for extension in ("png", "pdf"):
            figure.savefig(out_dir / f"{name}.{extension}", dpi=300)
        plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--connectome", type=Path, default=Path("connectome_219.npz"))
    parser.add_argument("--out-dir", type=Path, default=Path("kuramoto_noise_delay_results"))
    parser.add_argument("--lambda", dest="coupling", type=float, default=0.03)
    parser.add_argument("--gamma", type=float, default=5.0, help="Delay multiplier")
    parser.add_argument("--v-min", type=float, default=0.5, help="Minimum velocity in m/s")
    parser.add_argument("--v-max", type=float, default=50.0, help="Maximum velocity in m/s")
    parser.add_argument("--n-velocities", type=int, default=13)
    parser.add_argument("--sigmas", type=float, nargs="+", default=[0, 1, 2, 4, 8])
    parser.add_argument("--repeats", type=int, default=3, help="Noise seeds per nonzero sigma")
    parser.add_argument("--noise-group", choices=("all", "rich", "peripheral"), default="all")
    args = parser.parse_args()

    if not (np.isfinite([args.v_min, args.v_max]).all() and 0 < args.v_min < args.v_max):
        parser.error("Velocity bounds must be finite and satisfy 0 < v-min < v-max.")
    if not np.all(np.isfinite([args.coupling, args.gamma, *args.sigmas])):
        parser.error("Coupling, gamma, and sigma values must be finite.")
    if min(args.coupling, args.gamma, *args.sigmas) < 0:
        parser.error("Coupling, gamma, and sigma values must be nonnegative.")
    if args.n_velocities < 2 or args.repeats < 1:
        parser.error("Use at least two velocities and one repeat.")

    n, offsets, senders, weights, lengths, rich_mask = load_connectome(args.connectome)
    noise_mask = {
        "all": np.ones(n, dtype=bool),
        "rich": rich_mask,
        "peripheral": ~rich_mask,
    }[args.noise_group]
    n_noisy = noise_mask.sum()
    if n_noisy == 0:
        parser.error("The selected noise group contains no nodes.")
    gains = DT * args.coupling * weights  # lambda = K/N in kuramotoPureEdgev2.py
    velocities = np.geomspace(args.v_min, args.v_max, args.n_velocities)
    sigmas = sorted(set([0.0, *args.sigmas]))
    shape = (len(sigmas), len(velocities))
    mean_r = np.empty(shape)
    mean_exponent = np.empty(shape)
    exponent_sd = np.zeros(shape)

    steps = round(T_END / DT)
    discard_steps = round(T_DISCARD / DT)
    renorm_steps = round(RENORMALIZE_EVERY / DT)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.out_dir / "noise_delay_runs.csv"
    with csv_path.open("w", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow([
            "lambda", "gamma", "velocity_m_per_s", "max_delay_s", "sigma_total",
            "sigma_per_noisy_node", "noise_group", "noise_seed", "mean_global_R",
            "lyapunov_exponent_per_s",
        ])
        for column, velocity in enumerate(velocities):
            delays = np.rint(args.gamma * lengths / (1000 * velocity * DT)).astype(np.int64)
            max_delay = int(delays.max(initial=0))
            phases, tangent, omega_dt = initial_conditions(n, max_delay)

            for row, sigma in enumerate(sigmas):
                per_node = sigma / np.sqrt(n_noisy)
                noise_std = np.where(noise_mask, per_node * np.sqrt(DT), 0.0)
                repeats = args.repeats if sigma > 0 else 1
                results = np.empty((repeats, 2))

                # Pair the noise realizations across all velocities and amplitudes.
                for repeat in range(repeats):
                    noise_seed = FIRST_NOISE_SEED + repeat
                    results[repeat] = simulate(
                        phases.copy(), tangent.copy(), omega_dt, offsets, senders, gains,
                        delays, noise_std, noise_seed, steps, discard_steps, renorm_steps,
                    )
                    writer.writerow([
                        args.coupling, args.gamma, velocity, max_delay * DT, sigma, per_node,
                        args.noise_group, noise_seed if sigma > 0 else "",
                        *results[repeat],
                    ])
                    csv_file.flush()

                mean_r[row, column], mean_exponent[row, column] = results.mean(axis=0)
                if repeats > 1:
                    exponent_sd[row, column] = results[:, 1].std(ddof=1)
                print(
                    f"v={velocity:g} m/s  sigma={sigma:g}  R={mean_r[row, column]:.4f}  "
                    f"Lyapunov={mean_exponent[row, column]:+.4f} 1/s",
                    flush=True,
                )

    save_figures(args.out_dir, velocities, sigmas, mean_r, mean_exponent, exponent_sd, args)
    print(f"Saved CSV and figures in {args.out_dir}")


if __name__ == "__main__":
    main()
