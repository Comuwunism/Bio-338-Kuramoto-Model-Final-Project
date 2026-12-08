import json
import numpy as np
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.animation import FuncAnimation, PillowWriter
from pathlib import Path
from datetime import datetime

############################################
############# Initializing Parameters#######
############################################

# load 219-node connectome and 2D node layout coordinates
data = np.load("connectome_219.npz") # data acts like a key value pair where we can call information
N = int(data["n_vertices"]) # n_vertices returns an int
edges = data["edges"] # returns (num edges, 2) sized array
lengths = data["lengths"] # returns (num edges, 1) sized array
weights = data["weights"] if "weights" in data else np.ones(len(edges), dtype=float)
# Each of the individual vertices are given an index from 0 to 218 
# These arrays corresponding to the edges and their lengths have the starting node in 
# in the first column and the ending node in the second column

# Reuse exact 2D layout from your earlier run if available; otherwise compute spring layout
run_json = "study_connectome_219/runs/heat/sg0000_v025/run.json"
try:
    xy = np.asarray(json.loads(open(run_json).read())["vertices"])
except FileNotFoundError:
    G = nx.Graph()
    G.add_nodes_from(range(N))
    G.add_edges_from(edges)
    pos = nx.kamada_kawai_layout(G)
    xy = np.array([pos[i] for i in range(N)])

# Initializing the W adjacency matrix and L length matrix with zeroes
W = np.zeros((N, N), dtype=float)
L = np.zeros((N, N), dtype=float)
# For each pair of connected nodes, set the corresponding entries in the W and L matrices
for (u, v), w, length in zip(edges, weights, lengths): 
    W[u, v] = W[v, u] = w # sets connection weights from connectome_219.npz (defaults to 1.0 if unweighted)
    L[u, v] = L[v, u] = 40 #length

# Rescale W so mean weighted strength equals binary mean degree (~23.46)
binary_mean_deg = (W > 0).sum(axis=1).mean()
W = W * (binary_mean_deg / W.sum(axis=1).mean())

# 2. Partition into Rich-Club (top 15% strength) vs. Peripheral nodes
strength = W.sum(axis=1)
n_rich = int(np.ceil(0.15 * N)) # determining the number of rich-club nodes
rich_idx = np.argsort(strength)[::-1][:n_rich] # extracting the rich nodes and then indexing them
rich_mask = np.zeros(N, dtype=bool) # creating a mask for rich nodes \mathcal{R}
rich_mask[rich_idx] = True
periph_mask = ~rich_mask # defining the peripheral noise as \mathcal{P} := \mathcal{N} \setminus \mathcal{R}

##########################################
#### IMPORTANT PARAMETERS TO CHANGE ######
##########################################

# 3. Run Kuramoto SDE and return full phase trajectory theta(t, N)
dt = 0.002 # seconds, time step
T = 100.0 # seconds, time simulation
steps = int(T / dt) # number of time steps
K = 50 # coupling strength 
velocity = 1 # m/s, signal conduction velocity
sigma_total = 4.0 
delay_scaling = 5

# --- Experiment Flags & Metadata ---
use_weights = True   # set False if testing unweighted edges
use_delays = True   # set True when using theta_hist[cur - delay_steps, idx_j]
use_noise = False    # set True when using sigma_vec * sqrt_dt * rng.standard_normal(N)
seed = 42

# Tags so the results can be categorized based off their parameters
weight_tag = "weighted" if use_weights else "unweighted"
vel_tag = f"v={velocity:g}" if (use_delays and not np.isinf(velocity)) else "vInf"
sig_tag = f"sig={sigma_total:g}" if use_noise else "sig0"
del_tag = f"delay={delay_scaling:g}" if use_delays else "noDelay"
run_tag = f"L=40, K={K:g}, {vel_tag}, {del_tag}, {sig_tag}, T={T:g}"

# Creates e.g.: results/weighted/K50_vInf_sig0_T50_dt0.002_seed42/
out_dir = Path("results") / weight_tag / run_tag
out_dir.mkdir(parents=True, exist_ok=True)

# 219 x219 delay matrix  which finds the number of time steps (hence np.rint) for a signal of propagation velocity 'velocity' to travel along an edge of length L 
# So \Delta t_{ij} = L_{ij} / velocity and hence the number of time steps is given by \Delta t_{ij} / dt rounded to the nearest integer
# In case the velocity is infinite, the delay matrix is set to zero (though this should never be the case since we've set the velocity to a finite value)
delay_steps = np.zeros((N, N), dtype=int) if np.isinf(velocity) else np.rint(delay_scaling* (L / (velocity*1000)) / dt).astype(int)
# acquires the maximum delay in the delay matrix because we need to pad theta_hist by max_delay steps at the beginning
max_delay = int(delay_steps.max())
# Basically acts as something that gives back the receiving nodes (row i) and the sending nodes (column j)
# This is used later on for delay purposes so given a node i, we can access the delayed phases of its neighbors j using theta_hist[cur - delay_steps[i, j] (so going back in time by the delay), idx_j[i, j] (grabs the column j for any pair i,j )]
idx_j = np.broadcast_to(np.arange(N), (N, N))

##################################################
################# Simulate Phase #################
##################################################

def simulate_phases(sigma_vec, seed=42):
    rng = np.random.default_rng(seed)
    omega = rng.normal(loc=2 * np.pi * 10.0, scale=1.0, size=N) # draws the natural frequencies of the oscillators from a normal distribution
    theta_hist = np.zeros((steps + max_delay + 1, N)) # initializes the history of phases to zero and is basically the state vector for the simulation
    theta_hist[: max_delay + 1] = rng.uniform(0, 2 * np.pi, size=(max_delay + 1, N)) # randomly initializes the history of each oscillator (in order to be useful for the delay differential equation since it requires multiple values vs one initial conditoin)
    t = np.arange(steps) * dt # time vector t
    Z = np.zeros((steps, 3), dtype=complex) # initializes the global, rich, and peripheral complex order parameter Z for each time step
    sqrt_dt = np.sqrt(dt)

    # iterates over each time step
    for step in range(steps):
        cur = max_delay + step # current time t
        theta_cur = theta_hist[cur] # current phases of all oscillators at time t
        # theta_cur[None,:] turns it into a row vector and subtracting gives the pairwise phase differences between the current oscillator and its neighbors
        delayed_j =  theta_hist[cur - delay_steps, idx_j] #theta_cur[None, :] 
        coupling = np.sum(W * np.sin(delayed_j - theta_cur[:, None]), axis=1) / N
        noise = 0 #sigma_vec * sqrt_dt * rng.standard_normal(N)
        # adds in the noise and so this gives the full d \dot \theta_i
        theta_hist[cur + 1] = theta_cur + dt * (omega + K * coupling) + noise
        Z[step, 0] = np.mean(np.exp(1j * theta_cur)) # calculates the global complex order parameter Z at the current time step
        Z[step, 1] = np.mean(np.exp(1j * theta_cur[rich_mask])) # calculates the complex order parameter for rich neurons
        Z[step, 2] = np.mean(np.exp(1j * theta_cur[periph_mask])) # calculates the complex order parameter for peripheral neurons
    # returns the phases of the oscillators modulo 2π, time t, and the complex order parameter Z for each time step
    return np.mod(theta_hist[max_delay : max_delay + steps], 2 * np.pi), t, Z

# we divided by \sqrt M to normalize the noise for each group of oscillators so they have comparable noise levels
sigma_rich = np.where(rich_mask, sigma_total / np.sqrt(rich_mask.sum()), 0.0) # assigns noise to rich club
sigma_peri = np.where(periph_mask, sigma_total / np.sqrt(periph_mask.sum()), 0.0) # assigns noise to peripheral

# Z_rich contains arrays [step, 0-2] where 0 is the global order parameter, 1 is for the rich club, and 2 is for the peripheral nodes
phases_rich, t, Z_rich = simulate_phases(sigma_rich, seed=42) # runs rich club noise oscillators
phases_peri, _, Z_peri = simulate_phases(sigma_peri, seed=42) # runs peripheral noise oscillators
R_rich = np.abs(Z_rich)
R_peri = np.abs(Z_peri)
phi_rich = np.mod(np.angle(Z_rich), 2 * np.pi)
phi_peri = np.mod(np.angle(Z_peri), 2 * np.pi)
# Complex inner product Z_peri * conj(Z_rich) extracts exact phase difference in [-pi, pi] to 
# prevent a huge wall because the oscillations when plotting
phase_lag_rich_noise = np.angle(Z_rich[:, 2] * np.conj(Z_rich[:, 1]))
phase_lag_peri_noise = np.angle(Z_peri[:, 2] * np.conj(Z_peri[:, 1]))


#################################################
################### Plotting ####################
#################################################


####################
#### GIF ###########
####################
# 4. Render side-by-side animated GIF (~240 frames)
stride = max(1, steps // 240) 
frame_idx = np.arange(0, steps, stride)
segments = np.stack([xy[edges[:, 0]], xy[edges[:, 1]]], axis=1) # creates the line segments for the edges between nodes
node_sizes = np.where(rich_mask, 95, 22)  # rich-club hubs drawn larger

fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), dpi=100, facecolor="#faf9f6") # two subfigures in one figure
fig.suptitle(f"Network  ({weight_tag} | {run_tag})", fontsize=13, fontweight="bold", y=0.97)
scatters = []
titles = []

for ax, label in zip(axes, ["Rich-Club", "Peripheral"]):
    ax.set_facecolor("#faf9f6")
    lc = LineCollection(segments, colors="#cccccc", linewidths=0.4, alpha=0.35, zorder=1) # draws the lines
    ax.add_collection(lc)
    sc = ax.scatter(
        xy[:, 0], xy[:, 1], c=np.zeros(N), cmap="twilight", vmin=0, vmax=2 * np.pi,
        s=node_sizes, edgecolors="black", linewidths=0.3, zorder=2
    ) #  draws the nodes and there colors where cmap creates a lookup table for the colors based on the phase values
    ax.set_aspect("equal")
    ax.axis("off")
    scatters.append(sc)
    titles.append(ax.set_title(label, fontsize=12))

# color bar 
cbar = fig.colorbar(scatters[1], ax=axes.ravel().tolist(), shrink=0.8, pad=0.02, ticks=[0, np.pi, 2 * np.pi])
cbar.ax.set_yticklabels(["0", "π", "2π"])
cbar.set_label("Oscillator Phase θ (rad)")

def update(i):
    step = frame_idx[i]
    t_now = t[step]
    scatters[0].set_array(phases_rich[step]) # updates the colors of the rich-club nodes based on their current phases
    scatters[1].set_array(phases_peri[step]) # updates the colors of the peripheral nodes based on their current phases
    titles[0].set_text(f"Rich-Club Noise (t={t_now:.2f}s | R={R_rich[step, 0]:.2f})") # updates the title for the rich-club subfigure
    titles[1].set_text(f"Peripheral Noise (t={t_now:.2f}s | R={R_peri[step, 0]:.2f})") # updates the title for the peripheral subfigure
    return scatters + titles

# Save GIF and summary plot inside the parameter folder
gif_path = out_dir / f"anim_{run_tag}.gif"
anim = FuncAnimation(fig, update, frames=len(frame_idx), interval=60, blit=False)
anim.save(gif_path, writer=PillowWriter(fps=15))
plt.close(fig)
print(f"Saved {gif_path}")

#############################################
############## Order Parameter Time Series ##
#############################################

# Generate Time Series for the global/local order parameters R(t) and relative phase lag Delta Phi(t)
fig, ax_grid = plt.subplots(2, 2, figsize=(13, 7.5), dpi=150, facecolor="#faf9f6", sharex=True)
series_labels = ["Global", "Rich-Club ($\\mathcal{R}$)", "Peripheral ($\\mathcal{P}$)"]
colors = ["crimson", "dodgerblue", "limegreen"]

for col, (R_data, lag_data, panel_title) in enumerate(
    zip(
        [R_rich, R_peri],
        [phase_lag_rich_noise, phase_lag_peri_noise],
        ["Rich-Club Noise", "Peripheral Noise"]
    )
):
    # Top row: Order parameter magnitude R(t)
    ax_R = ax_grid[0, col]
    ax_R.set_facecolor("#faf9f6")
    for idx, (lbl, c) in enumerate(zip(series_labels, colors)):
        ax_R.plot(t, R_data[:, idx], label=lbl, color=c, linewidth=1.4)
    ax_R.set_title(panel_title, fontsize=12)
    ax_R.set_ylim(0, 1.05)
    ax_R.grid(True, alpha=0.25)

    # Bottom row: Relative phase lag Delta Phi(t) = Phi_P(t) - Phi_R(t) in [-pi, pi]
    ax_phi = ax_grid[1, col]
    ax_phi.set_facecolor("#faf9f6")
    # Mask jumps larger than pi so occasional wrap-arounds do not draw vertical lines
    lag_masked = np.where(np.abs(np.diff(lag_data, prepend=lag_data[0])) > np.pi, np.nan, lag_data)
    ax_phi.axhline(0.0, color="gray", linestyle="--", linewidth=0.9, alpha=0.6)
    ax_phi.plot(t, lag_masked, color="rebeccapurple", linewidth=1.3, label="$\\Phi_{\\mathcal{P}} - \\Phi_{\\mathcal{R}}$")
    ax_phi.set_xlabel("Time $t$ (s)")
    ax_phi.set_ylim(-np.pi, np.pi)
    ax_phi.set_yticks([-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi])
    ax_phi.set_yticklabels(["$-\\pi$", "$-\\pi/2$", "0", "$\\pi/2$", "$\\pi$"])
    ax_phi.grid(True, alpha=0.25)

ax_grid[0, 0].set_ylabel("Order Parameter $R(t)$")
ax_grid[1, 0].set_ylabel("Phase Lag $\\Delta\\Phi(t)$ (rad)")
ax_grid[0, 1].legend(loc="lower right", frameon=True)
ax_grid[1, 1].legend(loc="upper right", frameon=True)

# Saving stuff with parameters in title to prevent mixing stuff up
fig.suptitle(f"Order Parameters & Phase Lag ({weight_tag} | {run_tag})", fontsize=13, fontweight="bold")
fig_path = out_dir / f"order_params_{run_tag}.png"
plt.savefig(fig_path, dpi=200)
plt.close(fig)
print(f"Saved {fig_path}")


########################################
########### Poincare Plot ##############
########################################


def save_poincare_plot(x, out_dir, run_tag, label="R", tau=1, transient_frac=0.2, title=None):
    x = np.asarray(x)[int(len(x) * transient_frac):]
    x_n, x_next = x[:-tau], x[tau:]

    fig, ax = plt.subplots(figsize=(7, 7), facecolor="#faf9f6")
    ax.set_facecolor("#faf9f6")
    ax.plot(
        x_n,
        x_next,
        marker="o",
        linestyle="-",
        markersize=1,
        linewidth=0.8,
        color="steelblue",
        markerfacecolor="lightskyblue",
        markeredgecolor="black",
        markeredgewidth=0.4,
        alpha=0.75,
    )
    ax.set(
        xlabel=r"$x_n$",
        ylabel=rf"$x_{{n+{tau}}}$",
        title=title or f"Poincaré Plot ({label} | {run_tag})",
        aspect="equal",
    )
    ax.grid(True, alpha=0.25)

    fig.tight_layout()
    save_path = out_dir / f"poincare_{label}_tau{tau}_{run_tag}.png"
    plt.savefig(save_path, dpi=200)
    plt.close(fig)
    print(f"Saved {save_path}")

# Option A: Poincaré return map of the global order parameter R(t) (subsampled at GIF frames)
save_poincare_plot(R_rich[frame_idx, 0], out_dir, run_tag, label="R_global_richNoise", tau=1)
save_poincare_plot(R_peri[frame_idx, 0], out_dir, run_tag, label="R_global_periNoise", tau=1)

# Option B: Poincaré return map of the relative phase lag Delta Phi(t)
save_poincare_plot(phase_lag_rich_noise[frame_idx], out_dir, run_tag, label="dPhi_richNoise", tau=1)
save_poincare_plot(phase_lag_peri_noise[frame_idx], out_dir, run_tag, label="dPhi_periNoise", tau=1)

##########################################
########## Log Log Plot ##################
##########################################
def logLogPlot(x, y, out_dir, run_tag,x_label, y_label, label="R"):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    mask = (x > 0) & (y > 0)
    x, y = x[mask], y[mask]

    fig, ax = plt.subplots(facecolor="#faf9f6")
    ax.set_facecolor("#faf9f6")
    ax.loglog(
        x,
        y,
        marker="o",
        linestyle="-",
        markersize=2.5,
        linewidth=0.8,
        color="steelblue",
        markerfacecolor="lightskyblue",
        markeredgecolor="black",
        markeredgewidth=0.4,
        alpha=0.75,
    )
    ax.set(
        xlabel=x_label,
        ylabel =y_label,
        title=f"Log-Log Plot ({label} | {run_tag})",
    )
    ax.grid(True, which="both", alpha=0.25)

    fig.tight_layout()
    save_path = out_dir / f"loglog_{label}_{run_tag}.png"
    plt.savefig(save_path, dpi=200)
    plt.close(fig)
    print(f"Saved {save_path}")

logLogPlot(R_rich[frame_idx, 0], R_rich[frame_idx, 1], out_dir, run_tag, x_label="Global R", y_label="Rich Club R", label="Global R vs Rich Club R")



# Save numerical trajectories (subsampled phases + full-resolution Z and t)
npz_path = out_dir / f"sim_data_{run_tag}.npz"
np.savez_compressed(
    npz_path,
    t=t,
    Z_rich=Z_rich,
    Z_peri=Z_peri,
    phases_rich_sub=phases_rich[frame_idx],  # subsampled to keep file size compact (~1-2 MB)
    phases_peri_sub=phases_peri[frame_idx],
    rich_mask=rich_mask,
    periph_mask=periph_mask,
    strength=strength,
)
print(f"Saved {npz_path}")

