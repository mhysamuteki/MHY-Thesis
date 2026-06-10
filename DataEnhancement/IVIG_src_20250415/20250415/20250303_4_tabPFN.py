#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Feb  8 20:56:06 2025

@author: syaoran
"""
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn import metrics
from tabpfn import TabPFNClassifier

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
for train_path in [real_path,smote_path,fake_path,sds_path]:
    print(train_path)
    # Load data
    data_real = pd.read_csv(train_path,index_col=0).to_numpy()
    data_dim = data_real.shape[1]
    y_train = data_real[:,-1]
    X_train = data_real[:,:data_dim-1]
    
    data_test = pd.read_csv(val_path,index_col=0).to_numpy()
    y_test = data_test[:,-1]
    X_test = data_test[:,:data_dim-1]
    
    # Initialize a classifier
    clf = TabPFNClassifier()
    clf.fit(X_train, y_train)
    
    y_pred_prob = clf.predict_proba(X_test)[:,1] 
    
    fpr, tpr, thresholds = metrics.roc_curve(y_test, y_pred_prob)
    # Compute specificity: TNR = 1 - FPR
    tnr = 1 - fpr
    youden_j = tpr + tnr - 1
    max_j_idx = np.argmax(youden_j)

    best_threshold = thresholds[max_j_idx]
    best_sensitivity = tpr[max_j_idx]
    best_specificity = tnr[max_j_idx]
    
    y_pred = (y_pred_prob >= best_threshold).astype(int)
    best_accuracy = metrics.accuracy_score(y_test, y_pred)

    auc = metrics.roc_auc_score(y_test, y_pred_prob)
    
    print("best_accuracy:", best_accuracy)
    print("auc:", auc)
    print("specificity:", best_specificity)
    print("sensitivity:", best_sensitivity)
    

#%%
import pandas as pd
import shapiq
from tqdm.asyncio import tqdm
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn import metrics
from tabpfn import TabPFNClassifier
import warnings
warnings.filterwarnings("ignore")

train_path = "data/ori_train_data_20250208.csv"
val_path = "data/val_data_20250208.csv"

data_real = pd.read_csv(train_path,index_col=0).to_numpy()
data_dim = data_real.shape[1]
y_train = data_real[:,-1]
X_train = data_real[:,:data_dim-1]

data_test = pd.read_csv(val_path,index_col=0).to_numpy()
y_test = data_test[:,-1]
X_test = data_test[:,:data_dim-1]

# Initialize a classifier
clf = TabPFNClassifier()
clf.fit(X_train, y_train)

# Predict probabilities
prediction_probabilities = clf.predict_proba(X_train)
print("Train ROC AUC:", roc_auc_score(y_train, prediction_probabilities[:, 1]))
prediction_probabilities = clf.predict_proba(X_test)
print("Test ROC AUC:", roc_auc_score(y_test, prediction_probabilities[:, 1]))
#%%
import numpy as np

data_real = pd.read_csv(train_path,index_col=0)
data_dim = data_real.shape[1]
y_train = data_real.iloc[:,-1]
X_train = data_real.iloc[:,:data_dim-1]

data_test = pd.read_csv(val_path,index_col=0)
y_test = data_test.iloc[:,-1]
X_test = data_test.iloc[:,:data_dim-1]

clf = TabPFNClassifier()
clf.fit(X_train, y_train)

prediction_probabilities = clf.predict_proba(X_test)
baseline_score = roc_auc_score(y_test, prediction_probabilities[:, 1])
# Calculate permutation importance
feature_importance = {}
for feature in X_test.columns:
    X_val_shuffled = X_test.copy()
    X_val_shuffled[feature] = np.random.permutation(X_val_shuffled[feature])
    y_pred_shuffled = clf.predict(X_val_shuffled)
    shuffled_score = roc_auc_score(y_test, y_pred_shuffled)
    feature_importance[feature] = baseline_score - shuffled_score

# Sort features by importance
sorted_importance = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)
print("Permutation Importance:")
for feature, importance in sorted_importance:
    print(f"{feature}: {importance:.4f}")