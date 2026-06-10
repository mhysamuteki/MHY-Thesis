#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Feb 11 17:42:56 2025

@author: syaoran
"""
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn import metrics
from tabpfn import TabPFNClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.ensemble import RandomForestClassifier
import shap

import warnings
warnings.filterwarnings("ignore")


real_path = "data/ori_train_data_20250305.csv"
smote_path = "data/train_smoted_20250305.csv"
val_path = "data/val_data_20250305.csv"
fake_path = "Tabula/tabula_middle_padding_synthetic_data_20250305.csv"
sds_path = 'data/sds_data_20250305.csv'

train_path = sds_path

#%%

# selected_features = ['Na', 'TB', 'Ca', 'Rash', 'AspirinDay', 'ALB', 'ESR', 'WBC',
#                  'IVIGDay', 'Lips', 'Limbs', 'P', 'Sex', 'NervSys', 'Antibiotic',
#                  'MPV', 'RBC', 'RespSys', 'FeverDay',]
selected_features = ["TB","Na","Ca","Rash","CRP","Limbs","Cr","P","RBC","PLT",
                     "ALB","IVIGDay","UrineR","NervSys","Mg","MuscSys","HCT",
                     "r-GT","FeverDay"]

data_real = pd.read_csv(train_path,index_col=0)
y_train = data_real.loc[:,'Label']
X_train = data_real.loc[:,selected_features]

data_test = pd.read_csv(val_path,index_col=0)
y_test = data_test.loc[:,'Label']
X_test = data_test.loc[:,selected_features]

# Initialize a classifier
model1 = TabPFNClassifier()
model1.fit(X_train, y_train)
prediction_probabilities = model1.predict_proba(X_train)
print("TabPFN Train  AUC:", roc_auc_score(y_train, prediction_probabilities[:, 1]))
prediction_probabilities = model1.predict_proba(X_test)
print("TabPFN Test AUC:", roc_auc_score(y_test, prediction_probabilities[:, 1]))

model2 = HistGradientBoostingClassifier(random_state=42)
model2.fit(X_train, y_train)
prediction_probabilities = model2.predict_proba(X_train)
print("HGBT Train  AUC:", roc_auc_score(y_train, prediction_probabilities[:, 1]))
prediction_probabilities = model2.predict_proba(X_test)
print("HGBT Test AUC:", roc_auc_score(y_test, prediction_probabilities[:, 1]))

#%%% sds PDP
import numpy as np
import matplotlib.pyplot as plt
from sklearn.inspection import PartialDependenceDisplay

train_path = sds_path

data_real = pd.read_csv(train_path,index_col=0)
y_train = data_real.loc[:,'Label']
X_train = data_real.loc[:,selected_features]

X = X_train
# feature_names = ['IVIGDay','Na']

features_pair = [["Na","TB"],
                 ["IVIGDay",'FeverDay'],
                 ["IVIGDay",'Na'],
                 ["r-GT","TB"],
                 ["IVIGDay",'r-GT'],
                 ['IVIGDay','TB'],
                 ['ALB','RBC'],
                 ['FeverDay','PLT'],
                 ['PLT','Na']
                 ]

for feature_names in features_pair:
    features = tuple([X.columns.get_loc(feature) for feature in feature_names])
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True, sharey=True)
    
    # Plot Partial Dependence for Model 1
    display1 = PartialDependenceDisplay.from_estimator(model1, X, [features], 
                                                       feature_names=selected_features, ax=axes[0])
    axes[0].set_title("TabPFN")
    
    # Plot Partial Dependence for Model 2
    display2 = PartialDependenceDisplay.from_estimator(model2, X, [features], 
                                                       feature_names=selected_features, ax=axes[1])
    axes[1].set_title("HGBT")
    
    # Set the same y-axis limits
    ymin = min(axes[0].get_ylim()[0], axes[1].get_ylim()[0])
    ymax = max(axes[0].get_ylim()[1], axes[1].get_ylim()[1])
    
    axes[0].set_ylim(ymin, ymax)
    axes[1].set_ylim(ymin, ymax)
    
    plt.tight_layout()
    plt.savefig("TabPFN-HGBT_sds_"+feature_names[0]+"-"+feature_names[1]+"_PDP.svg", format='svg', dpi=300)
    plt.show()

#%%% real PDP
import numpy as np
import matplotlib.pyplot as plt
from sklearn.inspection import PartialDependenceDisplay

train_path = real_path

data_real = pd.read_csv(train_path,index_col=0)
y_train = data_real.loc[:,'Label']
X_train = data_real.loc[:,selected_features]

X = X_train
features_pair = [["Na","TB"],
                 ["IVIGDay",'FeverDay'],
                 ["IVIGDay",'Na'],
                 ["r-GT","TB"],
                 ["IVIGDay",'r-GT'],
                 ['IVIGDay','TB'],
                 ['ALB','RBC'],
                 ['FeverDay','PLT'],
                 ['PLT','Na']
                 ]

for feature_names in features_pair:
    features = tuple([X.columns.get_loc(feature) for feature in feature_names])
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True, sharey=True)
    
    # Plot Partial Dependence for Model 1
    display1 = PartialDependenceDisplay.from_estimator(model1, X, [features], 
                                                       feature_names=selected_features, ax=axes[0])
    axes[0].set_title("TabPFN")
    
    # Plot Partial Dependence for Model 2
    display2 = PartialDependenceDisplay.from_estimator(model2, X, [features], 
                                                       feature_names=selected_features, ax=axes[1])
    axes[1].set_title("HGBT")
    
    # Set the same y-axis limits
    ymin = min(axes[0].get_ylim()[0], axes[1].get_ylim()[0])
    ymax = max(axes[0].get_ylim()[1], axes[1].get_ylim()[1])
    
    axes[0].set_ylim(ymin, ymax)
    axes[1].set_ylim(ymin, ymax)
    
    plt.tight_layout()
    plt.savefig("TabPFN-HGBT_real_"+feature_names[0]+"-"+feature_names[1]+"_PDP.svg", format='svg', dpi=300)
    plt.show()

#%%

import matplotlib.pyplot as plt
from time import time

# selected_features = ['Na', 'TB', 'Ca', 'Rash', 'AspirinDay', 'ALB', 'ESR', 'WBC',
#                  'IVIGDay', 'Lips', 'Limbs', 'P', 'Sex', 'NervSys', 'Antibiotic',
#                  'MPV', 'RBC', 'RespSys', 'FeverDay',]
selected_features = ["Na","TB","ALB","AspirinDay","Rash","Limbs","P","NervSys",
                     "Mg","RDW-CV",'MLP',"Antibiotic","Lym"]

from tabpfn import TabPFNClassifier


X_sub = X.loc[:,selected_features]
X_test_sub = X_test.loc[:,selected_features]

tree_model = HistGradientBoostingClassifier(random_state=42)
llm_model = TabPFNClassifier(device='cuda')

tree_model.fit(X_sub,y)
llm_model.fit(X_sub,y)

y_pred1 = tree_model.predict_proba(X_test_sub)[:,1] 
y_pred2 = llm_model.predict_proba(X_test_sub)[:,1] 
y_true = y_test

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc
from sklearn.utils import resample

plt.figure(figsize=(4,4))

y_score = y_pred1
# ---------------------------------------------------------------------
# 2) Compute the "original" ROC curve (no bootstrap)
# ---------------------------------------------------------------------
fpr, tpr, thresholds = roc_curve(y_true, y_score)
roc_auc = auc(fpr, tpr)

# ---------------------------------------------------------------------
# 3) Bootstrap to get confidence bands for the ROC curve
# ---------------------------------------------------------------------
n_bootstraps = 1000
boot_tpr_array = []

# We'll define a common grid for FPR from 0 to 1
fpr_grid = np.linspace(0, 1, 100)

for i in range(n_bootstraps):
    # Resample indices with replacement
    indices = resample(range(len(y_true)), n_samples=len(y_true))
    
    # If the resampled dataset doesn't have both classes, skip
    if len(np.unique(y_true[list(indices)])) < 2:
        continue
    
    y_true_resampled = y_true[list(indices)]
    y_score_resampled = y_score[list(indices)]
    
    # Compute ROC for this bootstrap sample
    fpr_b, tpr_b, _ = roc_curve(y_true_resampled, y_score_resampled)
    
    # Interpolate TPR at our predefined FPR grid
    tpr_resampled_interpolated = np.interp(fpr_grid, fpr_b, tpr_b)
    boot_tpr_array.append(tpr_resampled_interpolated)

# Convert to numpy array for easier percentile calculation
boot_tpr_array = np.array(boot_tpr_array)

# Calculate mean and percentile bounds
tpr_mean = np.mean(boot_tpr_array, axis=0)
tpr_lower = np.percentile(boot_tpr_array, 2.5, axis=0)
tpr_upper = np.percentile(boot_tpr_array, 97.5, axis=0)

# ---------------------------------------------------------------------
# 4) Plot the ROC curve + 95% confidence band
# ---------------------------------------------------------------------


# Original ROC (one-shot estimate)
plt.plot(fpr, tpr, color='blue',
         label=f'HGBT (AUC = {roc_auc:.3f})')

# 95% CI band (from bootstrapped data)
plt.fill_between(fpr_grid, tpr_lower, tpr_upper, color='blue', alpha=0.2,
                 label='95% CI band')

y_score = y_pred2
# ---------------------------------------------------------------------
# 2) Compute the "original" ROC curve (no bootstrap)
# ---------------------------------------------------------------------
fpr, tpr, thresholds = roc_curve(y_true, y_score)
roc_auc = auc(fpr, tpr)

# ---------------------------------------------------------------------
# 3) Bootstrap to get confidence bands for the ROC curve
# ---------------------------------------------------------------------
n_bootstraps = 1000
boot_tpr_array = []

# We'll define a common grid for FPR from 0 to 1
fpr_grid = np.linspace(0, 1, 100)

for i in range(n_bootstraps):
    # Resample indices with replacement
    indices = resample(range(len(y_true)), n_samples=len(y_true))
    
    # If the resampled dataset doesn't have both classes, skip
    if len(np.unique(y_true[list(indices)])) < 2:
        continue
    
    y_true_resampled = y_true[list(indices)]
    y_score_resampled = y_score[list(indices)]
    
    # Compute ROC for this bootstrap sample
    fpr_b, tpr_b, _ = roc_curve(y_true_resampled, y_score_resampled)
    
    # Interpolate TPR at our predefined FPR grid
    tpr_resampled_interpolated = np.interp(fpr_grid, fpr_b, tpr_b)
    boot_tpr_array.append(tpr_resampled_interpolated)

# Convert to numpy array for easier percentile calculation
boot_tpr_array = np.array(boot_tpr_array)

# Calculate mean and percentile bounds
tpr_mean = np.mean(boot_tpr_array, axis=0)
tpr_lower = np.percentile(boot_tpr_array, 2.5, axis=0)
tpr_upper = np.percentile(boot_tpr_array, 97.5, axis=0)

# ---------------------------------------------------------------------
# 4) Plot the ROC curve + 95% confidence band
# ---------------------------------------------------------------------


# Original ROC (one-shot estimate)
plt.plot(fpr, tpr, color='red',
         label=f'TabPFN (AUC = {roc_auc:.3f})')

# 95% CI band (from bootstrapped data)
plt.fill_between(fpr_grid, tpr_lower, tpr_upper, color='red', alpha=0.2,
                 label='95% CI band')
# Reference line for a no-skill classifier
plt.plot([0, 1], [0, 1], 'b--', label='')

plt.xlim([0, 1.0])
plt.ylim([0, 1.0])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve with 95% Confidence Band')
plt.legend(loc='lower right')

plt.savefig('19features_TabPFN_HGBT_ROC.svg', format='svg', dpi=300)  
plt.show()
