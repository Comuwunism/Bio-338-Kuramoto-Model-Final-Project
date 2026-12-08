import networkx as nx
import numpy as np
from netneurotools import datasets

# Fetch the 234-node Lausanne (Cammoun 2012) scale-125 human structural connectome
d = datasets.fetch_famous_gmat("human_struct_scale125")
sc = np.asarray(d["conn"], dtype=float)# d["conn"]: (234, 234) structural connectivity matrix (empirical streamline weights)
dist = np.asarray(d["dist"], dtype=float) # d["dist"]: (234, 234) mean white-matter fiber tract lengths (in mm)
labels = np.asarray(d["labels"]).astype(str) # d["labels"]: (234,) anatomical parcellation names for each brain region

# Build a boolean mask to remove the 15 subcortical and brainstem structures retaining only the 219 cortical parcellation nodes
subcortical_keywords = (
    "thalamus", "caudate", "putamen", "pallidum", "hippocampus",
    "amygdala", "accumbens", "brain-stem", "brainstem", "subcort"
)
cortical_mask = np.array([
    not any(k in lbl.lower() for k in subcortical_keywords)
    for lbl in labels
])

# Fallback: if region label strings differ in formatting, pull the official
# cortical vs. subcortical metadata mask from the Cammoun 2012 MNI152 atlas
if cortical_mask.sum() != 219:
    print("Label filter matched", cortical_mask.sum(), "nodes; checking labels:", labels[np.where(~cortical_mask)[0]])
    atlas = datasets.fetch_cammoun2012("MNI152")
    info = atlas["info"]
    s125 = info[info["scale"] == "scale125"]
    if len(s125) == 234:
        cortical_mask = (s125["structure"] == "cortex").to_numpy()

# Slice both connectivity and fiber-distance matrices down to the 219x219 cortical subnetwork np.ix_ constructs an open mesh to index rows and columns simultaneously
sc = sc[np.ix_(cortical_mask, cortical_mask)]
dist = dist[np.ix_(cortical_mask, cortical_mask)]
cortical_labels = labels[cortical_mask]
assert sc.shape == (219, 219), f"Got shape {sc.shape}"

# 4. Enforce valid undirected graph properties on the connectivity matrix:
#    - Symmetrize to eliminate floating-point asymmetry (W_ij == W_ji)
#    - Zero the main diagonal to remove self-loops (W_ii == 0)
#    - Clamp any negative numerical artifacts to zero
sc = 0.5 * (sc + sc.T)
np.fill_diagonal(sc, 0.0)
sc[sc < 0] = 0.0

# Also clean the distance matrix so it is symmetric with zero self-distance
dist = 0.5 * (dist + dist.T)
np.fill_diagonal(dist, 0.0)
dist[dist < 0] = 0.0

# 5. Construct an undirected NetworkX graph from the weighted matrix `sc`.
#    Note: nx.from_numpy_array automatically stores nonzero entries of `sc`
#    as the edge attribute G[u][v]["weight"] and omits zero entries.
G = nx.from_numpy_array(sc)

# Extract the largest connected component (giant component) so no isolated nodes remain,
# and relabel nodes consecutively 0..N-1 in case any isolated vertex was dropped
giant = max(nx.connected_components(G), key=len)
G = nx.convert_node_labels_to_integers(G.subgraph(giant).copy(), first_label=0)

# 6. Attach node labels and both edge attributes ("weight" and "dist") explicitly
for idx, lbl in enumerate(cortical_labels):
    G.nodes[idx]["label"] = str(lbl)

for u, v in G.edges():
    G[u][v]["weight"] = float(sc[u, v])  # Empirical structural connection weight
    G[u][v]["dist"] = float(dist[u, v])  # Empirical white-matter tract length (mm)

# 7. Export edge-list arrays (edges, lengths, weights) into connectome_219.npz
#    so the Kuramoto simulation script can load weights directly alongside lengths
edge_list = np.array(list(G.edges()), dtype=np.int64)              # shape (E, 2)
edge_lengths = np.array([G[u][v]["dist"] for u, v in edge_list], dtype=np.float64)   # shape (E,)
edge_weights = np.array([G[u][v]["weight"] for u, v in edge_list], dtype=np.float64) # shape (E,)

np.savez(
    "connectome_219.npz",
    n_vertices=np.int64(G.number_of_nodes()),
    edges=edge_list,
    lengths=edge_lengths,
    weights=edge_weights,
    labels=cortical_labels,
)

# Also save the full GraphML/GML graph and dense 219x219 matrices
nx.write_gml(G, "connectome_219.gml")
np.save("sc_219.npy", sc)
np.save("dist_219.npy", dist)

print(
    f"Saved connectome_219.npz & connectome_219.gml: "
    f"{G.number_of_nodes()} nodes, {G.number_of_edges()} edges | "
    f"weight range=[{edge_weights.min():.4g}, {edge_weights.max():.4g}]"
)