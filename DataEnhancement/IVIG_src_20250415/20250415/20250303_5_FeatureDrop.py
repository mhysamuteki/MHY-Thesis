#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Feb  9 22:08:36 2025

@author: syaoran
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.ensemble import RandomForestClassifier

import warnings
warnings.filterwarnings("ignore")



#%%
real_path = "data/ori_train_data_20250305.csv"
smote_path = "data/train_smoted_20250305.csv"
val_path = "data/val_data_20250305.csv"
fake_path = "Tabula/tabula_middle_padding_synthetic_data_20250305.csv"
sds_path = 'data/sds_data_20250305.csv'

#%%
real_path = "data/composited_train_data_20250305.csv"
smote_path = "data/composited_train_smote_data_20250305.csv"
val_path = "data/composited_val_data_20250305.csv"
fake_path = "data/composited_tabula_middle_padding_synthetic_data_20250305.csv"
sds_path = 'data/composited_sds_data_20250305.csv'

#%%
data_real = pd.read_csv(sds_path,index_col=0)
data_dim = data_real.shape[1]
y = data_real.iloc[:,-1]
X = data_real.iloc[:,:data_dim-1]

data_val = pd.read_csv(val_path,index_col=0)
data_dim = data_real.shape[1]
y_test = data_val.iloc[:,-1]
X_test = data_val.iloc[:,:data_dim-1]

#%%
import pandas as pd
import matplotlib.pyplot as plt
from tabpfn import TabPFNClassifier
from sklearn.metrics import roc_auc_score

# Models
linear_model = LogisticRegression(random_state=42)
tree_model = HistGradientBoostingClassifier(random_state=42)
# tree_model =RandomForestClassifier(random_state=42) 
llm_model = TabPFNClassifier(device='cuda')
# Initialize
selected_features = []
remaining_features = list(X.columns)
feature_auc = []  # Store AUC results for plotting


# Reverse Feature Ablation
while remaining_features:
    auc_results = []
    for feature in remaining_features:
        current_features = selected_features + [feature]
        X_subset = X.loc[:, current_features]
        X_test_subset = X_test.loc[:, current_features]
        linear_model.fit(X_subset, y)
        linear_auc_train = roc_auc_score(y, linear_model.predict_proba(X_subset)[:, 1])
        linear_auc_test = roc_auc_score(y_test, linear_model.predict_proba(X_test_subset)[:, 1])
        
        tree_model.fit(X_subset, y)
        tree_auc_train = roc_auc_score(y, tree_model.predict_proba(X_subset)[:, 1])
        tree_auc_test = roc_auc_score(y_test, tree_model.predict_proba(X_test_subset)[:, 1])
        
        if len(current_features)>3:
            llm_model.fit(X_subset, y)
            llm_auc_train = roc_auc_score(y, llm_model.predict_proba(X_subset)[:, 1])
            llm_auc_test = roc_auc_score(y_test, llm_model.predict_proba(X_test_subset)[:, 1])
            # mean_auc = max(linear_auc_train,tree_auc_train,llm_auc_train)
            mean_auc = (linear_auc_train + tree_auc_train + llm_auc_train) / 3
            auc_results.append({
                'feature': feature,
                'mean_auc': mean_auc,
                'linear_auc_train': linear_auc_train,
                'linear_auc_test': linear_auc_test,
                'tree_auc_train': tree_auc_train,
                'tree_auc_test': tree_auc_test,
                'llm_auc_train': llm_auc_train,
                'llm_auc_test': llm_auc_test
            })
        else:
            # mean_auc = max(linear_auc_train,tree_auc_train )
            mean_auc = (linear_auc_train+tree_auc_train )/2
            auc_results.append({
                'feature': feature,
                'mean_auc': mean_auc,
                'linear_auc_train': linear_auc_train,
                'linear_auc_test': linear_auc_test,
                'tree_auc_train': tree_auc_train,
                'tree_auc_test': tree_auc_test,
                'llm_auc_train': 0,
                'llm_auc_test': 0
            })
        
    # Select the best feature
    best_result = max(auc_results, key=lambda x: x['mean_auc'])
    selected_features.append(best_result['feature'])
    remaining_features.remove(best_result['feature'])

    if len(current_features)<= 3:
        X_subset = X.loc[:, selected_features]
        X_test_subset = X_test.loc[:, selected_features]
        llm_model.fit(X_subset, y)
        llm_auc_train = roc_auc_score(y, llm_model.predict_proba(X_subset)[:, 1])
        llm_auc_test = roc_auc_score(y_test, llm_model.predict_proba(X_test_subset)[:, 1])
        # Record AUC results
        feature_auc.append({
            'num_features': len(selected_features),
            'mean_auc': best_result['mean_auc'],
            'linear_auc_train': best_result['linear_auc_train'],
            'linear_auc_test': best_result['linear_auc_test'],
            'tree_auc_train': best_result['tree_auc_train'],
            'tree_auc_test': best_result['tree_auc_test'],
            'llm_auc_train': llm_auc_train,
            'llm_auc_test': llm_auc_test,
            'added_feature': best_result['feature']
        })
    else:
        feature_auc.append({
            'num_features': len(selected_features),
            'mean_auc': best_result['mean_auc'],
            'linear_auc_train': best_result['linear_auc_train'],
            'linear_auc_test': best_result['linear_auc_test'],
            'tree_auc_train': best_result['tree_auc_train'],
            'tree_auc_test': best_result['tree_auc_test'],
            'llm_auc_train':best_result['llm_auc_train'],
            'llm_auc_test': best_result['llm_auc_test'],
            'added_feature': best_result['feature']
        })
    print("==========")
    print(selected_features)
    print(best_result)

# Convert results to DataFrame for plotting
results_df = pd.DataFrame(feature_auc)
#%%
results_df.to_csv('FeatureDrop_test_result_20250305.csv')

#%% interaction mat

# selected_features = ['Na', 'TB', 'Ca', 'Rash', 'AspirinDay', 'ALB', 'ESR', 'WBC',
#                  'IVIGDay', 'Lips', 'Limbs', 'P', 'Sex', 'NervSys', 'Antibiotic',
#                  'MPV', 'RBC', 'RespSys', 'FeverDay',]
selected_features = ["TB","Na","Ca","Rash","CRP","Limbs","Cr","P","RBC","PLT",
                     "ALB","IVIGDay","UrineR","NervSys","Mg","MuscSys","HCT",
                     "r-GT","FeverDay"]

import shap
import pandas as pd

#%%
# data_real = pd.read_csv(real_path,index_col=0)
data_real = pd.read_csv(sds_path,index_col=0)

data_dim = data_real.shape[1]
y = data_real.iloc[:,-1]
X = data_real.iloc[:,:data_dim-1]

tree_model = HistGradientBoostingClassifier(random_state=42)

X_sub = X.loc[:,selected_features]
tree_model.fit(X_sub,y)

# Create SHAP explainer
explainer = shap.TreeExplainer(tree_model)
interaction_sds = explainer.shap_interaction_values(X_sub)

#%%
data_real = pd.read_csv(real_path,index_col=0)


data_dim = data_real.shape[1]
y = data_real.iloc[:,-1]
X = data_real.iloc[:,:data_dim-1]

tree_model = HistGradientBoostingClassifier(random_state=42)

X_sub = X.loc[:,selected_features]
tree_model.fit(X_sub,y)

# Create SHAP explainer
explainer = shap.TreeExplainer(tree_model)
interaction_real = explainer.shap_interaction_values(X_sub)
#%%
interaction_real = interaction_real.mean(axis=0)  # Shape: [2140, 12, 12]
interaction_real = (interaction_real + interaction_real.T) / 2


interaction_sds = interaction_sds.mean(axis=0)  # Shape: [2140, 12, 12]
interaction_sds = (interaction_sds + interaction_sds.T) / 2
# Aggregate interaction importance


# 创建一个全零矩阵作为基础
n =19
result = np.zeros((n, n))
result[np.triu_indices(n, 1)] = interaction_real[np.triu_indices(n, 1)]
result[np.tril_indices(n, -1)] = interaction_sds[np.tril_indices(n, -1)]
#%%
interaction_matrix = pd.DataFrame(
    result,
    index=X_sub.columns,
    columns=X_sub.columns
)

def custom_normalize(df):
    max_val = df[df > 0].max().max()  # Maximum of all positive values
    min_val = df[df < 0].min().min()  # Minimum of all negative values (most negative)
    
    def normalize(x):
        if x > 0:
            return x / max_val if max_val != 0 else 0
        elif x < 0:
            return -x / min_val if min_val != 0 else 0
        return 0  # Keep zero values unchanged

    return df.applymap(normalize)

interaction_matrix.values[np.diag_indices_from(interaction_matrix)] = 0
df_zscore = custom_normalize(interaction_matrix)


import pandas  as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

#统计数热图,数据是矩阵
plt.figure(figsize=(4,4))
sns.set(font_scale=0.7)
sns.heatmap(df_zscore,cmap='vlag')#fmt = .1f 保留一位小数
plt.title('')
#百分比热图
plt.show()

#%%
df_zscore.to_csv('interaction_matrix_upreal_downsds_20250305.csv')

#%% ROC curve plot

from sklearn.inspection import PartialDependenceDisplay
import matplotlib.pyplot as plt
from time import time

# selected_features = ['Na', 'TB', 'Ca', 'Rash', 'AspirinDay', 'ALB', 'ESR', 'WBC',
#                  'IVIGDay', 'Lips', 'Limbs', 'P', 'Sex', 'NervSys', 'Antibiotic',
#                  'MPV', 'RBC', 'RespSys', 'FeverDay',]
selected_features = ["TB","Na","Ca","Rash","CRP","Limbs","Cr","P","RBC","PLT",
                     "ALB","IVIGDay","UrineR","NervSys","Mg","MuscSys","HCT",
                     "r-GT","FeverDay"]

from tabpfn import TabPFNClassifier


X_sub = X.loc[:,selected_features]
X_test_sub = X_test.loc[:,selected_features]

tree_model = HistGradientBoostingClassifier(random_state=42)
llm_model = TabPFNClassifier(device='cuda')

tree_model.fit(X_sub,y)
llm_model.fit(X_sub,y)

y_pred1 = tree_model.predict_proba(X_test_sub)[:,1] 
y_pred2 = llm_model.predict_proba(X_test_sub)[:,1] 
y_true = np.array(y_test)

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


#%%

import shap
from sklearn.ensemble import HistGradientBoostingRegressor 

model = HistGradientBoostingRegressor(random_state=42)
model.fit(X, y)
# Create an Explainer; SHAP will figure out the best explainer type 
# for HistGradientBoosting automatically (Tree or otherwise)

explainer = shap.TreeExplainer(
    model,
    data=X,
)
shap_values = explainer.shap_values(X_test)

# SHAP summary beeswarm plot
shap.plots.beeswarm(shap_values)


#%% PDP

import numpy as np
import matplotlib.pyplot as plt
from sklearn.inspection import PartialDependenceDisplay


# feature_names = ['IVIGDay','Na']
feature_names = ['ALB','RBC']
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
plt.savefig('TabPFN-HGBT_sds_ALB-RBC_PDP.svg', format='svg', dpi=300)
plt.show()
