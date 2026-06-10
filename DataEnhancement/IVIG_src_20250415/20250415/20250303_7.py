#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Feb 13 15:14:03 2025

@author: syaoran
"""

import numpy as np
import pandas as pd
from tabpfn import TabPFNClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, accuracy_score, confusion_matrix
from scipy.stats import norm

real_path = "data/ori_train_data_20250305.csv"
smote_path = "data/train_smoted_20250305.csv"
val_path = "data/val_data_20250305.csv"
fake_path = "Tabula/tabula_middle_padding_synthetic_data_20250305.csv"
sds_path = 'data/sds_data_20250305.csv'

selected_features = ["TB","Na","Ca","Rash","CRP","Limbs","Cr","P","RBC","PLT",
                     "ALB","IVIGDay","UrineR","NervSys","Mg","MuscSys","HCT",
                     "r-GT","FeverDay"]

train_data = pd.read_csv(real_path,index_col=0)
data_dim = train_data.shape[1]
y_train = train_data.loc[:,'Label']
X_train = train_data.loc[:,selected_features]

smote_data = pd.read_csv(smote_path,index_col=0)
y_smote = smote_data.loc[:,'Label']
X_smote = smote_data.loc[:,selected_features]

syn_data = pd.read_csv(fake_path,index_col=0)
syn_data = syn_data[syn_data['Label'].isin([0,1])]
y_syn = syn_data.loc[:,'Label']
X_syn = syn_data.loc[:,selected_features]

data_sds = pd.read_csv(sds_path,index_col=0)
y_sds = data_sds.loc[:,'Label']
X_sds = data_sds.loc[:,selected_features]

data_test = pd.read_csv(val_path,index_col=0)
y_test = data_test.loc[:,'Label']
X_test = data_test.loc[:,selected_features]

#%%
from sklearn.metrics import roc_curve
def get_best_threshold(y_true, y_proba):
    fpr, tpr, thresholds = roc_curve(y_true, y_proba)
    youden_index = tpr - fpr
    best_threshold = thresholds[np.argmax(youden_index)]
    return best_threshold

# Function to calculate performance metrics and 95% CI
def calculate_metrics_with_ci(y_true, y_proba, alpha=0.05):
    
    best_threshold = get_best_threshold(y_true, y_proba)
    y_pred = (y_proba >= best_threshold).astype(int)

    # Basic metrics
    auc = roc_auc_score(y_true, y_proba)
    acc = accuracy_score(y_true, y_pred)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    specificity = tn / (tn + fp)
    sensitivity = tp / (tp + fn)

    # Function to compute CI
    def compute_ci(metric, n_samples):
        z = norm.ppf(1 - alpha / 2)
        se = np.sqrt(metric * (1 - metric) / n_samples)
        ci_lower = metric - z * se
        ci_upper = metric + z * se
        return 100*ci_lower, 100*ci_upper

    # Compute 95% CIs
    auc_ci = compute_ci(auc, len(y_true))
    acc_ci = compute_ci(acc, len(y_true))
    spec_ci = compute_ci(specificity, len(y_true))
    sens_ci = compute_ci(sensitivity, len(y_true))

    return {
        "ROC AUC": (100*auc, auc_ci),
        "Accuracy": (100*acc, acc_ci),
        "Specificity": (100*specificity, spec_ci),
        "Sensitivity": (100*sensitivity, sens_ci)
    }

def calculate_metrics(y_true, y_proba):
    best_threshold = get_best_threshold(y_true, y_proba)
    y_pred = (y_proba >= best_threshold).astype(int)
    # Basic metrics
    auc = roc_auc_score(y_true, y_proba)
    acc = accuracy_score(y_true, y_pred)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    specificity = tn / (tn + fp)
    sensitivity = tp / (tp + fn)
    return {
        "ROC AUC": (100*auc,),
        "Accuracy": (100*acc,),
        "Specificity": (100*specificity,),
        "Sensitivity": (100*sensitivity,)
    }

# Models
models = {
    "HGBT":  HistGradientBoostingClassifier(random_state=42),
    "TabPFN": TabPFNClassifier()
}
datasets = [("Original",X_train,y_train),
            ("SMOTE",X_smote,y_smote),
            ("syn",X_syn,y_syn),
            ("SDS",X_sds,y_sds)]
# Store results
results = []

# Train each model on each dataset and evaluate on the test set
for model_name, model in models.items():
    for (set_name, X_train, y_train) in datasets:
        model.fit(X_train, y_train)
        y_proba = model.predict_proba(X_train)[:, 1]
        train_metrics = calculate_metrics(y_train, y_proba)

        y_proba = model.predict_proba(X_test)[:, 1]
        test_metrics = calculate_metrics_with_ci(y_test, y_proba)

        result = {
            "Model": model_name,
            "Dataset": f"{set_name}",
            "Train ROC AUC": f"{train_metrics['ROC AUC'][0]:.1f}",
            "Train Accuracy": f"{train_metrics['Accuracy'][0]:.1f}",
            "Train Specificity": f"{train_metrics['Specificity'][0]:.1f}",
            "Train Sensitivity": f"{train_metrics['Sensitivity'][0]:.1f}",
            "Test ROC AUC": f"{test_metrics['ROC AUC'][0]:.1f} ({test_metrics['ROC AUC'][1][0]:.1f}, {test_metrics['ROC AUC'][1][1]:.1f})",
            "Test Accuracy": f"{test_metrics['Accuracy'][0]:.1f} ({test_metrics['Accuracy'][1][0]:.1f}, {test_metrics['Accuracy'][1][1]:.1f})",
            "Test Specificity": f"{test_metrics['Specificity'][0]:.1f} ({test_metrics['Specificity'][1][0]:.1f}, {test_metrics['Specificity'][1][1]:.1f})",
            "Test Sensitivity": f"{test_metrics['Sensitivity'][0]:.1f} ({test_metrics['Sensitivity'][1][0]:.1f}, {test_metrics['Sensitivity'][1][1]:.1f})"
        }
        results.append(result)

# Convert to DataFrame and display
results_df = pd.DataFrame(results)

#%%
results_df.to_csv('mini_panel_modeling_20250320.csv')