"""
Code to perform Markov modelling using the selected features.

Note: most of this code is directly adapted from the PyEMMA2 documentation and tutorials:
    
    https://emma-project.org/
    
    Scherer et al. (2015) PyEMMA 2: A Software Package for Estimation, Validation and Analysis
    of Markov Models. Journal of Chemical Theory and Computation. Volume 11(11). 5525-5542. DOI: https://doi.org/10.1021/acs.jctc.5b00743

"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import mdtraj as md
import pandas as pd
import pyemma
import networkx as nx



# Load csv file with distance vectors Ca-Ca in nanometres
# Extract subset e.g., hESR1 vectors

df = pd.read_csv("Top_25_Features_14092025.csv", index_col=None).drop("trajectory", axis=1)
target = "hESR1"
temp = df[df["label"] == target]
temp = temp.drop("label", axis=1)
data_concatenated = temp.values



# Investigate suitable lag times for tICA discretisation

sns.set(rc={"figure.dpi":600, 'savefig.dpi':600})
sns.set_style(style="ticks")
sns.set_context("paper", font_scale=1.4)


lags = [5, 10, 25, 35, 50, 75, 100, 150, 200, 250, 350, 500] # dt = 0.1 so lag 350 = 35 ns

tica_models = [pyemma.coordinates.tica(data_concatenated, lag=lag) for lag in lags]

plt.figure(figsize=(9, 4))
sns.set_palette("viridis", n_colors=len(tica_models), desat=None, color_codes=False)

for model, lag in zip(tica_models, lags):
    plt.plot(np.arange(1, len(model.cumvar)+1), model.cumvar, 
             label=f"{lag / 10:.1f} ns", 
             alpha=0.6)
plt.axhline(0.95, color="black", linestyle='--', label="95% variance", lw=1)
plt.semilogx()
plt.xlabel("Number of TICA components")
plt.ylabel("Cumulative kinetic variance")
plt.legend(loc="upper left", bbox_to_anchor=(1, 1.05), frameon=False, ncols=2, title="Lag time")
plt.title("Kinetic variance vs components")
plt.tight_layout()
plt.show()


threshold = 0.95
print(f"\nNumber of TICA components needed to reach {threshold*100:.0f}% kinetic variance:")
for model, lag in zip(tica_models, lags):
    cumvar = model.cumvar
    num_components = np.argmax(cumvar >= threshold) + 1 # account for zero-indexing
    print(f"  Lag = {lag / 10:.1f} ns → {num_components:3d} components")



# Perform tICA analysis using the selected lag time
tica = pyemma.coordinates.tica(data_concatenated, lag=25, dim=13) 
tica_output = tica.get_output()
tica_concatenated = np.concatenate(tica_output)



# Plot the density and free energy landscapes on the first 2 dimensions to visualise
plt.figure(figsize=(4, 3))
pyemma.plots.plot_density(tica_concatenated[:,0], tica_concatenated[:,1], cmap="viridis")
plt.xlabel(f"IC 1")
plt.ylabel(f"IC 2")
plt.show()

plt.figure(figsize=(4, 3))
pyemma.plots.plot_free_energy(tica_concatenated[:,0], tica_concatenated[:,1])
plt.xlabel(f"IC 1")
plt.ylabel(f"IC 2")
plt.show()



# Identify the optimal number of clusters for k-means using VAMP2 score as a heuristic
# with cross-validation on five unvalidated MSMs 

n_clustercenters = [5, 10, 25, 50, 75, 100, 150, 200, 300, 500, 750, 1000, 1500, 2000, 3000]

scores = np.zeros((len(n_clustercenters), 5))
for n, k in enumerate(n_clustercenters):
    for m in range(5):

        _cl = pyemma.coordinates.cluster_kmeans(
            tica_output, k=k, max_iter=500, stride=1)
        _msm = pyemma.msm.estimate_markov_model(_cl.dtrajs, 5)
        scores[n, m] = _msm.score_cv(
            _cl.dtrajs, n=1, score_method="VAMP2", score_k=min(10, k))

fig, ax = plt.subplots()
lower, upper = pyemma.util.statistics.confidence_interval(scores.T.tolist(), conf=0.9)
ax.fill_between(n_clustercenters, lower, upper, alpha=0.3)
ax.plot(n_clustercenters, np.mean(scores, axis=1), "-o")
ax.semilogx()
ax.set_xlabel("$K$ cluster centres")
ax.set_ylabel("VAMP-2 score")
fig.tight_layout()



# cluster using optimal K microstates

cluster = pyemma.coordinates.cluster_kmeans(tica_output, k=75, max_iter=500, stride=1, fixed_seed=42)
dtrajs_concatenated = np.concatenate(cluster.dtrajs)



# Calculate implied timescales (ITS) over a range of lag times 

lags = [10, 20, 50, 75, 100, 150, 200, 300, 400, 500]
its = pyemma.msm.its(
    cluster.dtrajs, lags=lags, nits=9, errors="bayes", reversible=True, connected=True,
    mincount_connectivity=True)


fig, axes = plt.subplots(1, 2, figsize=(7, 3))
pyemma.plots.plot_density(tica_concatenated[:,0], tica_concatenated[:,1], 
                          ax=axes[0], cbar=False, alpha=0.3, cmap='viridis')
axes[0].scatter(cluster.clustercenters[:,0], cluster.clustercenters[:,1], s=8, c='tab:orange')
axes[0].set_xlabel("IC 1")
axes[0].set_ylabel("IC 2")
axes[0].set_title(r"$\mathcal{k}$ = 150")
pyemma.plots.plot_implied_timescales(its, ax=axes[1], units="ns", dt=0.1, xlog=False)
fig.tight_layout()



# Estimate a Bayesian MSM with n-states and validate with CK-test
msm = pyemma.msm.bayesian_markov_model(cluster.dtrajs, lag=150, dt_traj='0.1 ns', conf="0.95")

print('fraction of states used = {:f}'.format(msm.active_state_fraction))
print('fraction of counts used = {:f}'.format(msm.active_count_fraction))
#^ must both be 1.0


# Validate number of clusters

print(cluster.n_clusters)



# Validate number of clusters used in msm estimation

print(len(msm.active_set))



# Validate stationary distribution and sum of weights
print(msm.stationary_distribution)     
print("sum of weights = {:f}".format(msm.pi.sum()))



def its_separation_err(ts, ts_err):
    """
    Error propagation from ITS standard deviation to timescale separation.
    
    From the PyEMMA penta-peptide example: http://emma-project.org/latest/tutorials/notebooks/00-pentapeptide-showcase.html
    """
    return ts[:-1] / ts[1:] * np.sqrt(
        (ts_err[:-1] / ts[:-1])**2 + (ts_err[1:] / ts[1:])**2)

nits = 15
timescales_mean = msm.sample_mean("timescales", k=nits)
timescales_std = msm.sample_std("timescales", k=nits)
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].errorbar(
    range(1, nits + 1),
    timescales_mean,
    yerr=timescales_std,
    fmt=".", markersize=10)
axes[1].errorbar(
    range(1, nits),
    timescales_mean[:-1] / timescales_mean[1:],
    yerr=its_separation_err(
        timescales_mean,
        timescales_std),
    fmt=".",
    markersize=10,
    color="C0")
for i, ax in enumerate(axes):
    ax.set_xticks(range(1, nits + 1))
    ax.grid(True, axis="x", linestyle=":")
axes[0].axhline(msm.lag * 0.1, lw=1.5, color="k")
axes[0].axhspan(0, msm.lag * 0.1, alpha=0.3, color="k")
axes[0].set_xlabel("implied timescale index")   
axes[0].set_ylabel("implied timescales / ns")
axes[1].set_xticks(range(1, nits))
axes[1].set_xticklabels(
    ["{:d}/{:d}".format(k, k + 1) for k in range(1, nits + 2)],
    rotation=45)
axes[1].set_xlabel("implied timescale indices")
axes[1].set_ylabel("timescale separation")
fig.tight_layout()



nstates = 5 # set to number of macrostates
pyemma.plots.plot_cktest(msm.cktest(nstates, mlags=4), units='ns', dt=0.1)



# Visualise the stationary distribution, reweighted free-energy and eigenvectors of the validated MSM

print(msm.stationary_distribution)     
print('sum of weights = {:f}'.format(msm.pi.sum()))

fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharex=True, sharey=True)
pyemma.plots.plot_contour(
    *tica_concatenated[:, :2].T,
    msm.pi[dtrajs_concatenated],
    ax=axes[0],
    mask=True,
    cbar_label="stationary distribution",
    cmap="viridis")
pyemma.plots.plot_free_energy(
    *tica_concatenated[:, :2].T,
    weights=np.concatenate(msm.trajectory_weights()),
    ax=axes[1],
    legacy=False)
for ax in axes.flat:
    ax.set_xlabel("IC 1")
axes[0].set_ylabel("IC 2")
axes[0].set_title("Stationary distribution")
axes[1].set_title("Reweighted free energy surface")
fig.tight_layout()



eigvec = msm.eigenvectors_right()
print("first eigenvector is one: {} (min={}, max={})".format(
    np.allclose(eigvec[:, 0], 1, atol=1e-15), eigvec[:, 0].min(), eigvec[:, 0].max()))

fig, axes = plt.subplots(1, 6, figsize=(16, 3))
for i, ax in enumerate(axes.flat):
    pyemma.plots.plot_contour(
        tica_concatenated[:,0], tica_concatenated[:,1], eigvec[dtrajs_concatenated, i + 1], ax=ax, cmap='PiYG',
        cbar_label='{}. right eigenvector'.format(i + 2), mask=True)
    ax.set_xlabel("IC1")
    ax.set_ylabel("IC2")
fig.tight_layout()



# Save progress (example filenames below)
msm.save("hERa_bayesian.pyemma", model_name="msm", overwrite=True)
tica.save("hERa_bayesian.pyemma", model_name="tICA", overwrite=True)
cluster.save("hERa_bayesian.pyemma", model_name="tICA_clusters", overwrite=True)



# Coarse-grain the MSM with Perron cluster cluster analysis (PCCA) and Transition path theroy (TPT)

msm.pcca(nstates)



# Stationary probabilities of metastable states

for i, s in enumerate(msm.metastable_sets):
    print('π_{} = {:f}'.format(i + 1, msm.pi[s].sum()))
    


# Kinetic analysis of the MSM and get mean-first passage times

print("state\tπ\t\tG/kT")
for i, s in enumerate(msm.metastable_sets):
    p = msm.pi[s].sum()
    print("{}\t{:f}\t{:f}".format(i + 1, p, -np.log(p)))

    

# Visualise fuzzy assignments for metstable states

fig, axes = plt.subplots(1, 4, figsize=(16, 3))
for i, ax in enumerate(axes.flat):
    pyemma.plots.plot_contour(
        tica_concatenated[:,0],
        tica_concatenated[:,1],
        msm.metastable_distributions[i][dtrajs_concatenated],
        ax=ax,
        cmap="Blues",
        mask=True,
        cbar_label="metastable distribution {}".format(i + 1))
    ax.set_xlabel("IC1")
axes[0].set_ylabel("IC2")
fig.tight_layout()



# Visualise states (crisp assignments on the tICA representation)
metastable_traj = msm.metastable_assignments[dtrajs_concatenated]

fig, ax = plt.subplots(figsize=(5, 4))
_, _, misc = pyemma.plots.plot_state_map(
    *tica_concatenated[:, :2].T, metastable_traj, ax=ax, cmap="viridis")
ax.set_xlabel("IC 1")
ax.set_ylabel("IC 2")
misc["cbar"].set_ticklabels([r"$\mathcal{S}_%d$" % (i + 1)
                             for i in range(nstates)])
fig.tight_layout()



# Extract and save the top n microstate contributions of the mestable macrostates

highest_membership = msm.metastable_distributions.argmax(1)
coarse_state_centers = cluster.clustercenters[msm.active_set[highest_membership]]
micro_state_assignments = msm.metastable_assignments



# Get PDB structures of the metastable macrostates

pcca_samples = msm.sample_by_distributions(msm.metastable_distributions, 50)

pdb = md.load("")
pdb_top = pdb.topology



# Read in trajectory files and concatenate into single trajectory,
# then save frames reading from pcca samples indices

traj1 = md.load("", top=pdb)
traj2 = md.load("", top=pdb)
traj3 = md.load("", top=pdb)

merged = md.join([traj1,traj2,traj3])

indices = []
for arr in pcca_samples:
    z = arr[:,1]
    indices.append(z)
indices = [list(arr) for arr in indices]
indices_df = pd.DataFrame(indices).T  
    
for counter, lst in enumerate(indices):
    frames = merged[lst]
    frames.save_pdb("pcca_samples_{}.pdb".format(counter + 1)) 



# Extract mean first passage times (MFPT) between states and coarse-grain flux

mfpt = np.zeros((nstates, nstates))
for i in range(nstates):
    for j in range(nstates):
        mfpt[i, j] = msm.mfpt(
            msm.metastable_sets[i],
            msm.metastable_sets[j])


print("MFPT / ns:")
mfpt_df = pd.DataFrame(np.round(mfpt, decimals=2), index=range(1, nstates + 1), 
                       columns=range(1, nstates + 1))



inverse_mfpt = np.zeros_like(mfpt)
nz = mfpt.nonzero()
inverse_mfpt[nz] = 1.0 / mfpt[nz]

imfpt_df = pd.DataFrame(inverse_mfpt,index=range(1, nstates + 1), columns=range(1, nstates + 1))

pyemma.plots.plot_network(
    inverse_mfpt,
    arrow_label_format="%.1f ns",
    arrow_labels=mfpt,
    arrow_scale=3.0,
    state_labels=range(1, nstates + 1),
    size=12,
    state_sizes=highest_membership)
    


# Create networkX object of the MSM

transition_matrix = msm.transition_matrix

assignments = msm.metastable_assignments

G = nx.Graph()
num_nodes = len(transition_matrix)
G.add_nodes_from(range(1, num_nodes + 1))

for i in range(num_nodes):
    for j in range(i + 1, num_nodes):  # Only consider upper triangle to avoid duplicate edges
        weight = transition_matrix[i][j]
        if weight > 0:
            G.add_edge(i + 1, j + 1, weight=weight) 
     
            
assignment_list = assignments.tolist()
for i, attribute in enumerate(assignment_list):
    G.nodes[i + 1]['attribute'] = attribute
    
nx.write_graphml(G, "hERa_MSM.graphml")       
            
            

# Save everything (example filenames below)

msm.save("hERa_bayesian.pyemma", model_name="msm", overwrite=True)
tica.save("hERa_bayesian.pyemma", model_name="tICA", overwrite=True)
cluster.save("hERa_bayesian.pyemma", model_name="tICA_clusters", overwrite=True)

np.savetxt("hERa_microstate_assignments.csv", assignments.reshape(-1,1), delimiter=",")
np.savetxt("hERa_MSM_transition_matrix.csv", transition_matrix, delimiter=",")
np.savetxt("hERa_tICA_coords.csv", tica_concatenated, delimiter=",")
np.savetxt("hERa_microstate_assignments.csv", dtrajs_concatenated.reshape(-1,1), delimiter=",")
np.savetxt("hERa_eigvectors.csv", eigvec, delimiter=",")
np.savetxt("hERa_state_size.csv", highest_membership, delimiter=",")
mfpt_df.to_csv("hERa_mfpt_matrix.csv")
np.savetxt("hERa_inverse_mfpt.csv", inverse_mfpt, delimiter=",")
indices_df.to_csv("hERa_pcca_frames.csv")
