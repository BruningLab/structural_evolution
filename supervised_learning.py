"""
XGBoost model training for selection of features for Markov modelling. 

This code takes as input a csv file containing variance threshold filtered features and a label column
assigning each receptor e.g., "hESR1", "rfESR1" etc
      
"""

import pandas as pd
import numpy as np
import mdtraj as md
from sklearn.preprocessing import LabelEncoder, label_binarize
from sklearn.model_selection import train_test_split, RandomizedSearchCV, GroupKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_curve, auc
from sklearn.metrics import classification_report, precision_recall_curve, average_precision_score, roc_auc_score
from xgboost import XGBClassifier
import joblib
import matplotlib.pyplot as plt
import seaborn as sns



# calculate vectors --> repeat this step for each receptor

# Load topology and trajectories

top = md.load("topology.pdb")

traj1 = md.load("", top=top)
traj2 = md.load("", top=top)
traj3 = md.load("", top=top)

trajs =[traj1, traj2, traj3]


# Load ca indices file (obtained from md.topology.select("name CA") and then filtered)

ca_indices = np.array(pd.read_csv("", header=None))


# Get pairs of indices

flat_array = ca_indices.ravel()
i, j = np.triu_indices(flat_array.size, k=1)
non_self_pairs = flat_array[i], flat_array[j]
ca_pairs = np.column_stack(non_self_pairs)
ca_pairs = ca_pairs.astype(int)
np.savetxt("_ca_pairs.csv", ca_pairs, delimiter=",")


# Calculate distances

dist_list = []

for traj in trajs:
    
    dists = md.compute_distances(traj, ca_pairs)
    dist_list.append(dists)

data = np.concatenate(dist_list).round(3) # rename i.e., hERa_data
data_df = pd.DataFrame(data)
data_df.columns = [f"V{i+1}" for i in range(data_df.shape[1])]
data_df["label"] = "hESR1" # rename


# Save the distance vector data and repeat above for other receptors

data_df.to_csv("")


# Merge the data into one frame and calculate column variances, then filter by threshold
# pre-load the dataframes below

merged = pd.concat([hERa_data_df, hERb_data_df, rfERa_data_df, rfERb_data_df, rfERg_data_df])
merged = merged.reset_index(drop=True)

column_variances = {}

selected_cols = []

for col in merged.columns:
    if col == "label":  # skip label column
        continue
    
    # Convert to float32 on-the-fly for memory efficiency
    col_data = merged[col].astype("float32", copy=False).to_numpy() 
    col_var = np.var(col_data) 
    
    column_variances[col] = col_var
    
    if col_var > 0.1:
        selected_cols.append(col)

selected_cols.append("label")

filtered_df = merged[selected_cols]

variance_df = pd.DataFrame.from_dict(column_variances, orient="index", columns=["variance"])

filtered_df.to_csv("")
variance_df.to_csv("")

df = pd.read_csv("ER_LBD_filtered_features.csv", index_col=[0]) #pre-filtered with a variance threshold of 0.1



# Add protein/trajectory label to each frame

n_frames = 10001 # frames per trajectory
proteins = ["hESR1", "hESR2", "rfESR1", "rfESR2", "rfESR3"] 
trajs_per_protein = 3

traj_labels = []
for protein in proteins:
    for t in range(trajs_per_protein):
        traj_labels.extend([f"{protein}_{t}"] * n_frames)

# Add as a new column
df["trajectory"] = traj_labels
feature_columns = [c for c in df.columns if c not in ["label", "trajectory"]]

X = df[feature_columns].values
y = LabelEncoder().fit_transform(df["label"].values)
groups = df["trajectory"].values



# Split train and test sets by trajectory to minimise data leakage...

train_idx, test_idx = [], []
np.random.seed(42)

for prot in proteins:
    prot_trajs = [f"{prot}_{t}" for t in range(trajs_per_protein)]
    test_traj = np.random.choice(prot_trajs, size=1, replace=False)
    train_trajs = [t for t in prot_trajs if t not in test_traj]
    
    test_idx.extend(df[df["trajectory"].isin(test_traj)].index)
    train_idx.extend(df[df["trajectory"].isin(train_trajs)].index)

    
test_trajs_included = df.iloc[test_idx]["trajectory"].str.split("_").str[0].unique()
assert set(test_trajs_included) == set(proteins), "Not all proteins are represented in the test set!"
print("All proteins are represented in the test split.")
    

X_train, X_test = X[train_idx], X[test_idx]
y_train, y_test = y[train_idx], y[test_idx]
groups_train = groups[train_idx]
groups_test = groups[test_idx]

param_dict = {
    "learning_rate": [0.1, 0.01],
    "max_depth": [3, 5, 7],
    "n_estimators": [50, 100, 150, 200],
    "subsample": [0.5, 0.8, 1.0],
    "colsample_bytree": [0.5, 0.8, 1.0]}

gkf = GroupKFold(n_splits=3)

random_search = RandomizedSearchCV(
    estimator=XGBClassifier(verbosity=0),
    param_distributions=param_dict,
    n_iter=10,
    cv=gkf,  # pass the splitter, not the indices
    scoring="precision_weighted",
    refit=True,
    verbose=2,
    random_state=42,
    n_jobs=-1
)


random_search.fit(X_train, y_train, groups=groups_train)
best_params = random_search.best_params_
print("Best Hyperparameters:", best_params)


#Best Hyperparameters: {'subsample': 0.5, 'n_estimators': 100, 'max_depth': 5, 'learning_rate': 0.1, 'colsample_bytree': 0.5}

train_idx_final, val_idx = train_test_split(np.arange(len(X_train)), test_size=0.2, random_state=42, shuffle=True) #validation set i.e., 20% training dta
X_train_final, X_val = X_train[train_idx_final], X_train[val_idx]
y_train_final, y_val = y_train[train_idx_final], y_train[val_idx]

best_model = XGBClassifier(**best_params, verbosity=0, random_state=42)
best_model.fit(
    X_train_final, y_train_final,
    eval_set=[(X_val, y_val)],
    eval_metric=["aucpr", "mlogloss", "merror"],
    early_stopping_rounds=10,
    verbose=True
)


y_prob = best_model.predict_proba(X_test)
auc_test = roc_auc_score(pd.get_dummies(y_test), y_prob, multi_class="ovr") #one-vs-rest
print(f"Test AUC: {auc_test:.4f}") # rounded


y_pred = best_model.predict(X_test)
report = classification_report(y_test, y_pred)
print(report)

with open("classification_report_14092025.txt", "w") as f:
    f.write(report)


joblib.dump(best_model, "xgboost_best_model.joblib")



# Plot the confusion matrix

cm = confusion_matrix(y_test, y_pred)
cm = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]
print(cm)


confusion_matrix = pd.DataFrame(data=cm, 
                                index=["$h$ER\u03B1", "$h$ER\u03B2", "$rf$ER\u03B1", "$rf$ER\u03B2", "$rf$ER\u03B3"],
                                columns=["$h$ER\u03B1", "$h$ER\u03B2", "$rf$ER\u03B1", "$rf$ER\u03B2", "$rf$ER\u03B3"])

sns.set(rc={'figure.figsize': (3.5, 2.5)})
sns.set(rc={"figure.dpi": 600, 'savefig.dpi': 600})
sns.set_style(style="ticks")
sns.set_context("paper")
sns.set_palette('viridis')

ax = sns.heatmap(confusion_matrix, annot=True, annot_kws={"size": 6},
                 cmap="Blues", linewidths=0.25, linecolor="grey",
                 vmin=0, vmax=1, cbar_kws={"shrink": 0.7})
ax.set_xticklabels(ax.get_xticklabels(), size=7)
ax.set_yticklabels(ax.get_yticklabels(), rotation=0, size=7)

confusion_matrix.to_csv("confusion_matrix.csv")


#get the important data
feature_importance = pd.DataFrame({"Feature": feature_columns,
                                   "Importance": best_model.feature_importances_},
                                  index=feature_columns).sort_values(
                                           by="Importance",
                                           ascending=False)
       
feature_importance.to_csv("ImportantFeatures.csv")                            
                              


# Extract the top 25 features
            
top_n = 25
top_features = feature_importance.head(top_n)["Feature"].tolist()


# Create new dataframe with only top features + label + trajectory

df_top = df[top_features + ["label", "trajectory"]]


# Save for downstream analysis

df_top.to_csv(f"Top_{top_n}_Features.csv", index=False)



# Plot the importance of each features

sns.set(rc={'figure.figsize':(3,6)})
sns.set(rc={"figure.dpi":600, 'savefig.dpi':600})
sns.set_style(style="ticks")
sns.set_context("paper", font_scale=1)
sns.set_palette('viridis')

ax = sns.barplot(data=feature_importance.head(50), x="Importance", y="Feature",
                 color="black", orient = "h") #change the numer of features shown as required

ax.set_ylabel("Feature",fontsize=14)
ax.set_xlabel("Importance",fontsize=14)

plt.xticks(rotation=45, ha="right", rotation_mode="anchor") 
plt.yticks(size=7)
sns.despine()



# Do UMAP visualisation
import umap

reducer = umap.UMAP(n_neighbors=10, min_dist=0.1)
embedding = reducer.fit_transform(top_features)


sns.set(rc={'figure.figsize':(4,3)})
sns.set(rc={"figure.dpi":600, 'savefig.dpi':600})
sns.set_style(style="ticks")
sns.set_context("paper", font_scale=1.4)
sns.set_palette('viridis')


sns.scatterplot(x=embedding[:,0], y=embedding[:,1], hue=df["label"], edgecolor=None, 
                alpha=0.05, s=10, palette="tab10")
plt.xlabel("UMAP 1")
plt.ylabel("UMAP 2")
plt.legend(loc="upper left", bbox_to_anchor=(1,1.05), frameon=False)
sns.despine()

