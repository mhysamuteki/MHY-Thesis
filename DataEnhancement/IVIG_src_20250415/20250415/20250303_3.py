#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Feb  8 13:53:19 2025

@author: syaoran
"""
import numpy as np
import pandas as pd
from collections import Counter
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import roc_auc_score
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import accuracy_score

real_path = "data/ori_train_data_20250305.csv"
smote_path = "/media/syaoran/RAID/IVIG/data/train_smoted_20250305.csv"
val_path = "/media/syaoran/RAID/IVIG/data/val_data_20250305.csv"
fake_path = "/media/syaoran/RAID/IVIG/Tabula/tabula_middle_padding_synthetic_data_20250305.csv"

feature_names = pd.read_csv(smote_path,index_col=0).columns

scaler_real = MinMaxScaler()

train_data = pd.read_csv(smote_path,index_col=0).to_numpy()
data_dim = train_data.shape[1]
y_train = train_data[:,-1]
X_train = train_data[:,:data_dim-1]

val_data = pd.read_csv(val_path,index_col=0).to_numpy()
y_val = val_data[:,-1]
X_val = val_data[:,:data_dim-1]

syn_data = pd.read_csv(fake_path,index_col=0)
syn_data = syn_data[syn_data['Label'].isin([0,1])].to_numpy()
y_syn = syn_data[:,-1]
X_syn = syn_data[:,:data_dim-1]

# Scaling the independent features of train and test datasets   
scaler_real.fit(X_train)
X_train_scaled = scaler_real.transform(X_train)
X_val_scaled = scaler_real.transform(X_val)
X_syn_scaled = scaler_real.transform(X_syn)

# Train a baseline classifier on real data
clf = RandomForestClassifier(n_estimators=300, random_state=42)
clf.fit(X_train_scaled, y_train)

# Predict on validation set
y_val_pred = clf.predict(X_val_scaled)
val_auc = roc_auc_score(y_val, y_val_pred)
print("val auc: %.4f" %val_auc)

# Perturbation-based reliability assessment
X_syn_perturbed = X_syn_scaled + np.random.normal(0, 0.1, X_syn_scaled.shape)  # Add Gaussian noise
y_synth_pred_original = clf.predict_proba(X_syn_scaled)[:, 1]  # Get probability scores
y_synth_pred_perturbed = clf.predict_proba(X_syn_perturbed)[:, 1]

# Compute similarity score (PCS equivalent for tabular data)
pcs_scores = np.abs(y_synth_pred_original - y_synth_pred_perturbed)

# Define thresholds for selection
tau_s = 0.2  # Minimum probability threshold
tau_pcs = 0.2 # PCS stability threshold

# Apply selection criteria
selected_indices = (np.abs(y_synth_pred_original -0.5) > tau_s) & (pcs_scores > tau_pcs)
print("selected %d syn samples" % sum(selected_indices))
synth_selected = syn_data[selected_indices]

sds_data = pd.DataFrame(synth_selected, columns=feature_names)
print(Counter(sds_data['Label'].values))

#%%
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import roc_auc_score, log_loss
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from sklearn import svm

# Paths to your data files
smote_path = "/media/syaoran/RAID/IVIG/data/train_smoted_20250305.csv"
fake_path = "/media/syaoran/RAID/IVIG/Tabula/tabula_middle_padding_synthetic_data_20250305.csv"

# Load SMOTE (real) data and split into train (70%) and test (30%)
real_df = pd.read_csv(smote_path, index_col=0)
feature_names = real_df.columns

train_df, test_df = train_test_split(real_df, test_size=0.3, random_state=42)
train_data = train_df.to_numpy()
test_data = test_df.to_numpy()
data_dim = train_data.shape[1]

y_train = train_data[:, -1]
X_train = train_data[:, :data_dim-1]

y_test = test_data[:, -1]
X_test = test_data[:, :data_dim-1]

# Scale features using training set statistics
scaler = MinMaxScaler()
scaler.fit(X_train)
X_train_scaled = scaler.transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train a baseline classifier on the SMOTE training set
baseline_clf = RandomForestClassifier(n_estimators=10, random_state=42)
baseline_clf.fit(X_train_scaled, y_train)
baseline_proba_test = baseline_clf.predict_proba(X_test_scaled)[:, 1]
baseline_auc = roc_auc_score(y_test, baseline_proba_test)
print("Baseline AUC on test set:", baseline_auc)
baseline_logloss = log_loss(y_test, baseline_proba_test)
print("Baseline log loss on test set:", baseline_auc)
# Load synthetic data and scale it
synthetic_df = pd.read_csv(fake_path, index_col=0)
synthetic_df = synthetic_df[synthetic_df['Label'].isin([0, 1])]  # keep only valid labels
synthetic_data = synthetic_df.to_numpy()
data_dim_syn = synthetic_data.shape[1]
y_syn = synthetic_data[:, -1]
X_syn = synthetic_data[:, :data_dim_syn-1]
X_syn_scaled = scaler.transform(X_syn)  # use the same scaler

# Define grid for thresholds: x (tau_s) and y (tau_pcs) both in [0, 0.5]
x_thresholds = np.linspace(0, 0.5, 51)  # e.g., 0, 0.05, ..., 0.5
y_thresholds = np.linspace(0, 0.5, 51)
auc_diff_matrix = np.zeros((len(y_thresholds), len(x_thresholds)))  # rows: tau_pcs, cols: tau_s

# Grid search over threshold pairs
for i, tau_s in enumerate(x_thresholds):
    for j, tau_pcs in enumerate(y_thresholds):
        # Perturb synthetic samples: add Gaussian noise
        X_syn_perturbed = X_syn_scaled + np.random.normal(0, 0.1, X_syn_scaled.shape)
        # Get predictions on original and perturbed synthetic samples
        y_syn_pred_original = baseline_clf.predict_proba(X_syn_scaled)[:, 1]
        y_syn_pred_perturbed = baseline_clf.predict_proba(X_syn_perturbed)[:, 1]
        pcs_scores = np.abs(y_syn_pred_original - y_syn_pred_perturbed)
        
        # Select samples: confident predictions (away from 0.5) and high PCS scores
        selected_indices = (np.abs(y_syn_pred_original - 0.5) > tau_s) & (pcs_scores > tau_pcs)
        num_selected = np.sum(selected_indices)
        
        # If too few samples are selected, skip training for this pair
        if num_selected < 100:
            auc_diff_matrix[j, i] = np.nan
            continue
        
        X_syn_selected = X_syn_scaled[selected_indices]
        y_syn_selected = y_syn[selected_indices]
        
        # Train a new classifier on the selected synthetic data
        sds_clf = RandomForestClassifier(n_estimators=10, random_state=42)
        sds_clf.fit(X_syn_selected, y_syn_selected)
        y_sds_proba_test = sds_clf.predict_proba(X_test_scaled)[:, 1]
        sds_auc = roc_auc_score(y_test, y_sds_proba_test)
        sds_logloss = log_loss(y_test, y_sds_proba_test)
        # Record the difference: SDS model AUC - baseline AUC
        auc_diff_matrix[j, i] = sds_logloss - baseline_logloss
        print(f"tau_s: {tau_s:.2f}, tau_pcs: {tau_pcs:.2f}, Selected: {num_selected}, SDS AUC: {sds_auc:.3f}, Diff: {auc_diff_matrix[j,i]:.3f}")

#%%%
from matplotlib.colors import TwoSlopeNorm

# Determine the norm centered at 0
norm = TwoSlopeNorm(vmin=np.nanmin(auc_diff_matrix), vcenter=0, vmax=np.nanmax(auc_diff_matrix))

plt.figure(figsize=(8,6))
plt.imshow(auc_diff_matrix, origin='lower', cmap='bwr', norm=norm,
          extent=[x_thresholds[0], x_thresholds[-1], y_thresholds[0], y_thresholds[-1]],
          aspect='auto')
cbar = plt.colorbar(label='Log Loss Improvement (Baseline Loss - SDS Loss)')
plt.xlabel('Minimum probability threshold (tau_s)')
plt.ylabel('PCS stability threshold (tau_pcs)')
plt.title('Heatmap of Test Log Loss Improvement vs. Thresholds')
plt.show()

#%%
sds_data.to_csv("data/sds_data_20250228-1.csv")

#%%
import seaborn as sns
sns.histplot(data=y_synth_pred_original)
sns.histplot(data=pcs_scores)
#%% add features
real_path = "/media/syaoran/RAID/IVIG/data/ori_train_data_20250228.csv"
smote_path = "/media/syaoran/RAID/IVIG/data/train_smoted_20250228.csv"
val_path = "/media/syaoran/RAID/IVIG/data/val_data_20250228.csv"
fake_path = "/media/syaoran/RAID/IVIG/Tabula/tabula_middle_padding_synthetic_data_20250228.csv"
sds_path = '/media/syaoran/RAID/IVIG/data/sds_data_20250228-1.csv'

df_list = [("train",real_path),
           ("train_smote",smote_path),
           ("val",val_path),
           ("tabula_middle_padding_synthetic",fake_path),
           ("sds",sds_path)]

for name, path in df_list:
    df = pd.read_csv(path,index_col=0)

    # Ensure the necessary columns exist
    required_columns = ["ALB", "WBC", "ANC", "Lym", "PLT", "RBC", "GLB", "CRP", "TB"]
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        print(f"Warning: Missing columns {missing_columns} in the DataFrame")
    # Compute the new columns
    df["ALB-dNLR"] = df["ALB"] * (df["WBC"] - df["ANC"]) / df["ANC"]
    df['ALB-dNLR'] = df['ALB-dNLR']/10
    df['ALB-dNLR'] = 1 / (1 + np.exp(-df['ALB-dNLR'])) 

    df["L1"] = df["Lym"] / df["WBC"]
    df["N1"] = df["ANC"] / df["WBC"]
    df["CALLY"] = df["ALB"] * df["Lym"]
    df["RPR"] = df["PLT"] / df["RBC"]
    df["PVR"] = df["PLT"] / df["ALB"]
    df["BA"] = df["GLB"] / df["ALB"]
    df["CAR"] = df["CRP"] / df["ALB"]
    df["CLI"] = df["ANC"] / df["Lym"]
    
    df["ALBI"] = (0.66 * np.log10(df["TB"])) + (-0.085 * df["ALB"])
    df['ALBI'] = 1 / (1 + np.exp(-df['ALBI'])) 
    
    df = df[[c for c in df.columns if c != 'Label'] + ['Label']]
    
    df_cleaned = df.replace([np.inf, -np.inf], np.nan).dropna()
    
    df_cleaned.to_csv('data/composited_'+name+'_data_20250228-1.csv')

