import json
import numpy as np
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.animation import FuncAnimation, PillowWriter

# load 219-node connectome and 2D node layout coordinates
data = np.load("connectome_219.npz") # data acts like a key value pair where we can call information
N = int(data["n_vertices"]) # n_vertices returns an int
edges = data["edges"] # returns (num edges, 2) sized array
lengths = data["lengths"] # returns (num edges, 1) sized array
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
for (u, v), length in zip(edges, lengths): 
    W[u, v] = W[v, u] = 1.0 # currently the weightings are all the same (unweighted)
    L[u, v] = L[v, u] = length

# Rescale W so mean weighted strength equals binary mean degree (~23.46)
binary_mean_deg = (W > 0).sum(axis=1).mean()
W = W * (binary_mean_deg / W.sum(axis=1).mean())

# 2. Partition into Rich-Club (top 15% strength) vs. Peripheral nodes
strength = W.sum(axis=1)
n_rich = int(np.ceil(0.15 * N) )# determining the number of rich-club nodes
rich_idx = np.argsort(strength)[::-1][:n_rich]# extracting the rich nodes and then indexing them
rich_mask = np.zeros(N, dtype=bool)# creating a mask for rich nodes \mathcal{R}
rich_mask[rich_idx] = True
periph_mask = ~rich_mask # defining the peripheral noise as \mathcal{P} := \mathcal{N} \setminus \mathcal{R}

# 3. Run Kuramoto SDE and return full phase trajectory theta(t, N)
dt = 0.002 # time step
T = 50.0 # time simulation
steps = int(T / dt) # number of time steps
K = 50.0 # coupling strength 
velocity = 5.0 # signal conduction velocity
sigma_total = 4.0 

# 219 x219 delay matrix  which finds the number of time steps (hence np.rint) for a signal of propagation velocity 'velocity' to travel along an edge of length L 
# So \Delta t_{ij} = L_{ij} / velocity and hence the number of time steps is given by \Delta t_{ij} / dt rounded to the nearest integer
# In case the velocity is infinite, the delay matrix is set to zero (though this should never be the case since we've set the velocity to a finite value)
delay_steps = np.zeros((N, N), dtype=int) if np.isinf(velocity) else np.rint((L / velocity) / dt).astype(int)
# acquires the maximum delay in the delay matrix because we need to pad theta_hist by max_delay steps at the beginning
max_delay = int(delay_steps.max())
# Basically acts as something that gives back the receiving nodes (row i) and the sending nodes (column j)
# This is used later on for delay purposes so given a node i, we can access the delayed phases of its neighbors j using theta_hist[cur - delay_steps[i, j] (so going back in time by the delay), idx_j[i, j] (grabs the column j for any pair i,j )]
idx_j = np.broadcast_to(np.arange(N), (N, N))

def simulate_phases(sigma_vec, seed=42):
    rng = np.random.default_rng(seed)
    omega = rng.normal(loc=2 * np.pi * 10.0, scale=1.0, size=N) # draws the natural frequencies of the oscillators from a normal distribution
    theta_hist = np.zeros((steps + max_delay + 1, N)) # initializes the history of phases to zero and is basically the state vector for the simulation
    theta_hist[: max_delay + 1] = rng.uniform(0, 2 * np.pi, size=(max_delay + 1, N)) # randomly initializes the history of each oscillator (in order to be useful for the delay differential equation since it requires multiple values vs one initial conditoin)
    R = np.zeros(steps) # initializes the order parameter R for each time step
    sqrt_dt = np.sqrt(dt)

    # iterates over each time step
    for step in range(steps):
        cur = max_delay + step # current time t
        theta_cur = theta_hist[cur] # current phases of all oscillators at time t
        # theta_cur[None,:] turns it into a row vector and subtracting gives the pairwise phase differences between the current oscillator and its neighbors
        delayed_j = theta_cur[None, :] # theta_hist[cur - delay_steps, idx_j]
        # gives the dt term 
        coupling = np.sum(W * np.sin(delayed_j - theta_cur[:, None]), axis=1) / N
        noise = 0 #sigma_vec * sqrt_dt * rng.standard_normal(N)
        # adds in the noise and so this gives the full d \dot \theta_i
        theta_hist[cur + 1] = theta_cur + dt * (omega + K * coupling) + noise
        R[step] = np.abs(np.mean(np.exp(1j * theta_cur))) # calculates the order parameter R at the current time step
    # returns the phases of the oscillators modulo 2π and the order parameter R for each time step
    return np.mod(theta_hist[max_delay : max_delay + steps], 2 * np.pi), R 

# we divided by \sqrt M to normalize the noise for each group of oscillators so they have comparable noise levels
sigma_rich = np.where(rich_mask, sigma_total / np.sqrt(rich_mask.sum()), 0.0) # assigns noise to rich club
sigma_peri = np.where(periph_mask, sigma_total / np.sqrt(periph_mask.sum()), 0.0) # assigns noise to peripheral

phases_rich, R_rich = simulate_phases(sigma_rich, seed=42) # runs rich club noise oscillators
phases_peri, R_peri = simulate_phases(sigma_peri, seed=42) # runs peripheral noise oscillators

# 4. Render side-by-side animated GIF (~240 frames)
stride = max(1, steps // 240) 
frame_idx = np.arange(0, steps, stride)
segments = np.stack([xy[edges[:, 0]], xy[edges[:, 1]]], axis=1) # creates the line segments for the edges between nodes
node_sizes = np.where(rich_mask, 95, 22)  # rich-club hubs drawn larger

fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), dpi=100, facecolor="#faf9f6") # two subfigures in one figure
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
    t_now = step * dt
    scatters[0].set_array(phases_rich[step]) # updates the colors of the rich-club nodes based on their current phases
    scatters[1].set_array(phases_peri[step]) # updates the colors of the peripheral nodes based on their current phases
    titles[0].set_text(f"Rich-Club Noise (t={t_now:.2f}s | R={R_rich[step]:.2f})") # updates the title for the rich-club subfigure
    titles[1].set_text(f"Peripheral Noise (t={t_now:.2f}s | R={R_peri[step]:.2f})") # updates the title for the peripheral subfigure
    return scatters + titles

# creates animation and saves the figure
anim = FuncAnimation(fig, update, frames=len(frame_idx), interval=60, blit=False)
anim.save("kuramotoNoNoise.gif", writer=PillowWriter(fps=15))
plt.close(fig)
print("Saved kuramotoNoNoiseDelay.gif")