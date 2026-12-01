"""
Network analysis of sequence space

This code takes as an input an alignment of amino acid sequences in fasta format. There is the option to create
three graphs:
    - a mininum spanning tree
    - a network connecting nodes only if the Hamming distance is equal to 1 (used in manuscript)
    - a fully connected graph with edge weights proportional to Hamming distance. Used for calculating
      shortest mutational paths with Dijkstra's algorithm
      
This code also contains scripting to calculate sequence constraint AUCs using sequence counts and the
input alignment of non-redundant sequences.

"""


import json
from collections import Counter

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import seaborn as sns
from Bio import AlignIO
from tqdm import tqdm



# Load alignments (for each region after filtering)

# non-redundant = reduced to non-redundant sequences
# full_alignment = all sequences

# LBP: 64 genotypes, 1084 sequences
# AF2: 105 genotypes, 1083 sequences
# AN: 188 genotypes, 1077 sequences
# DI: 444 genotypes, 1071 sequences

alignment = AlignIO.read("non-redundant_alignment.fasta", "fasta")
large_aln = AlignIO.read("full_alignment.fasta", "fasta")

seq_ids = [rec.id for rec in alignment]
sequence_list = [str(rec.seq).upper() for rec in alignment]
large_seqs = [str(rec.seq).upper() for rec in large_aln]



# Count how often each sequence (genotype) occurs in the full alignment

def count_sequence_occurrences(alignment, large_seqs):
    counts = {}
    for rec in alignment:
        s = str(rec.seq).upper()
        counts[rec.id] = sum(s in s2 for s2 in large_seqs)
    return counts

count_by_id = count_sequence_occurrences(alignment, large_seqs)

for seq_id, count in count_by_id.items():
    print(f"{seq_id}: {count} occurrences in the full alignment")



# Calculate Hamming distance matrix

seqs = np.array([list(s) for s in sequence_list])
hamming_dist_matrix = (seqs[:, None, :] != seqs[None, :, :]).sum(axis=2)
ham_mat = pd.DataFrame(hamming_dist_matrix, index=seq_ids, columns=seq_ids)



# Helper function to build a graph with sequence IDs as nodes

def build_graph(max_dist=None):
    """Fully connected if max_dist is None, otherwise only edges with d <= max_dist.
    Each edge stores Hamming distance as 'weight' and 1/(1+d) as 'similarity'."""
    graph = nx.Graph()
    for rec in alignment:
        graph.add_node(rec.id,
                       count=int(count_by_id.get(rec.id, 0)),
                       sequence=str(rec.seq))
    for i, a in enumerate(seq_ids):
        for j in range(i + 1, len(seq_ids)):
            d = int(ham_mat.iat[i, j])
            if max_dist is None or d <= max_dist:
                graph.add_edge(a, seq_ids[j], weight=d, similarity=1.0 / (1.0 + d))
    return graph



def add_louvain_communities(graph, seed=42):
    # Louvain treats edge weight as connection strength, so use similarity,
    # instead of Hamming distance (which would group the most dissimilar sequences)
    partitions = nx.community.louvain_communities(graph, weight="similarity", seed=seed)
    for community_label, nodes in enumerate(partitions):
        for node in nodes:
            graph.nodes[node]["community"] = community_label
    return partitions



def total_edge_weight(graph):
    return sum(d["weight"] for _, _, d in graph.edges(data=True))



# Fully connected graph and pairwise shortest paths

g = build_graph()

alignment_dict = {rec.id: {"seq": str(rec.seq), "description": rec.description}
                  for rec in alignment}


def shortest_paths_(start, end):
    try:
        length, path = nx.single_source_dijkstra(g, start, end, weight="weight")
    except nx.NetworkXNoPath:
        print("No path found between nodes", start, "and", end)
        return None
    return path, length, [alignment_dict[n]["seq"] for n in path]


shortest_paths = {}
for i in tqdm(range(len(seq_ids))):
    for j in range(i + 1, len(seq_ids)):
        res = shortest_paths_(seq_ids[i], seq_ids[j])
        if res is None:
            continue
        path, length, node_seqs = res
        shortest_paths.setdefault(seq_ids[i], {})[seq_ids[j]] = {
            "path": path, "length": length, "node_seqs": node_seqs}

all_path_lengths = [v["length"] for d in shortest_paths.values() for v in d.values()]

with open("shortest_paths.json", "w") as f:
    json.dump(shortest_paths, f)
nx.write_graphml(g, "connected_graph.graphml")



# Plot distribution of shortest path lengths

sns.set(rc={"figure.figsize": (3, 3), "figure.dpi": 1200, "savefig.dpi": 1200})
sns.set_style(style="ticks")
sns.set_context("paper", font_scale=1.3)

fig, ax = plt.subplots()
ax.hist(all_path_lengths, bins=15, color="tab:gray")
ax.grid(axis="y")
ax.set_ylabel("Count")
ax.set_xlabel("Shortest path length")
sns.despine()
fig.savefig("shortest_path_lengths.png", bbox_inches="tight")
plt.show()



# Minimum spanning tree (MST) + Louvain communities

mst = nx.minimum_spanning_tree(g, weight="weight", algorithm="prim")

original_weight = total_edge_weight(g)
mst_weight = total_edge_weight(mst)
print(f"\nTotal edge weight: full graph = {original_weight}, MST = {mst_weight}")

mst_partitions = add_louvain_communities(mst)
print(f"MST: {len(mst_partitions)} communities")

nx.write_graphml(mst, "MST_network.graphml")



# Threshold network: edges only between sequences within k substitutions

k = 1

graph = build_graph(max_dist=k)

for node, attributes in graph.nodes(data=True):
    print(f"{node}: count={attributes['count']}")

print(f"\nThreshold k={k}: {graph.number_of_edges()} edges, "
      f"{nx.number_connected_components(graph)} connected components, "
      f"{nx.number_of_isolates(graph)} isolated sequences")

partitions_ = add_louvain_communities(graph)
community_sizes = Counter(graph.nodes[n]["community"] for n in graph.nodes)
print(f"{len(partitions_)} communities; sizes: {sorted(community_sizes.values(), reverse=True)}")



# Save stuff

nx.write_graphml(graph, "_.graphml")
ham_mat.to_csv("_hamming_dist_matrix.csv")

count_df = pd.DataFrame({"Seq": sequence_list,
                         "Count": [count_by_id[s] for s in seq_ids]},
                        index=seq_ids)
count_df.to_csv("_seqs_count.csv")




# Fraction of sequences reached from each source within n mutational steps

# Use one global step range so every node's curve has the same length
# (per-node maxima gave ragged columns padded with NaN).

max_step = int(hamming_dist_matrix.max())
steps = np.arange(max_step + 1)

# fractions[step, node] = fraction of sequences within `step` of `node`
fractions = (hamming_dist_matrix[:, :, None] <= steps).mean(axis=0).T

fractions_df = pd.DataFrame(fractions, index=steps, columns=seq_ids)
fractions_df.index.name = "Steps"
fractions_df.to_csv("fractions_reached.csv")



# Plot fraction reached vs. steps

sns.set(rc={"figure.figsize": (3, 3), "figure.dpi": 1200, "savefig.dpi": 1200})
sns.set_style(style="ticks")
sns.set_context("paper", font_scale=1.4)

fig, ax = plt.subplots()
ax.plot(fractions_df.index, fractions_df.values, color="tab:grey", alpha=0.33, lw=0.66)
ax.plot(fractions_df.index, fractions_df.mean(axis=1), lw=2.25)
# adjust accordingly
# ax.set_xticks([0, 5, 10, 15, 20])
ax.set_ylabel("Fraction reached")
ax.set_xlabel("Steps")
sns.despine()
fig.savefig("fractions_reached.png", bbox_inches="tight")
plt.show()




""" Calculate sequence constraint and AUCs for each functional region """

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn import metrics


# Sequence constraint per functional region
# Genotypes ranked from most to least common,
# x = fraction of genotypes, y = cumulative fraction of the population.
# AUC = 0.5 means every genotype is equally common (no concentration);
# AUC -> 1 means the population is concentrated in a few genotypes.

regions = {
    "LBP": "ER_LBD_LBP_seqs_count.csv",
    "AF2": "ER_LBD_AF2_seqs_count.csv",
    "AN":  "ER_LBD_allosteric_network_seqs_count.csv",
    "DI":  "ER_LBD_dimer_interface_seqs_count.csv",
}
linestyles = {"LBP": "-", "AF2": "--", "AN": "-", "DI": "--"}



def cumulative_curve(counts):
    counts = np.sort(np.asarray(counts, dtype=float))[::-1]  # most common first
    n = len(counts)
    x = np.arange(n + 1) / n                                  # 0, 1/n, ..., 1
    y = np.concatenate([[0.0], np.cumsum(counts) / counts.sum()])
    return x, y



curves, aucs = {}, {}

for name, path in regions.items():
    counts = pd.read_csv(path, index_col=0)["Count"].to_numpy()
    x, y = cumulative_curve(counts)
    curves[name] = (x, y)
    aucs[name] = metrics.auc(x, y)
    print(f"{name}: {len(counts)} genotypes, {int(counts.sum())} sequences, "
          f"AUC = {aucs[name]:.3f}, Gini = {2 * aucs[name] - 1:.3f}")


### output results
# LBP: 64 genotypes, 1084 sequences, AUC = 0.932, Gini = 0.863
# AF2: 105 genotypes, 1083 sequences, AUC = 0.895, Gini = 0.790
# AN: 188 genotypes, 1077 sequences, AUC = 0.874, Gini = 0.747
# DI: 444 genotypes, 1071 sequences, AUC = 0.760, Gini = 0.521



# Plot the curves

sns.set(rc={"figure.figsize": (3, 3), "figure.dpi": 1200, "savefig.dpi": 1200})
sns.set_style(style="ticks")
sns.set_context("paper", font_scale=1.4)

fig, ax = plt.subplots()
for name, (x, y) in curves.items():
    ax.plot(x, y, lw=2, ls=linestyles[name], label=name)
ax.plot([0, 1], [0, 1], ls="--", color="black", lw=1)

ticks = [0, 0.25, 0.5, 0.75, 1]
ticklabels = ["0", "0.25", "0.5", "0.75", "1"]
ax.set_xticks(ticks, labels=ticklabels)
ax.set_yticks(ticks, labels=ticklabels)
ax.set_xlabel("Fraction of genotypes", fontsize=12)
ax.set_ylabel("Fraction of population", fontsize=12)

ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.04, 1),
          borderaxespad=0, fontsize=14)
sns.despine()
fig.savefig("region_constraint_curves.png", bbox_inches="tight")
plt.show()





