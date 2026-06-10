#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Feb  7 23:50:32 2025

@author: syaoran
"""
import numpy as np
import pandas as pd 
from sklearn import metrics
from sklearn.preprocessing import MinMaxScaler,StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn import svm
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier

from xgboost import XGBClassifier
# from gplearn.genetic import SymbolicClassifier
# from rulefit import RuleFit
#from dython.nominal import compute_associations
import warnings

warnings.filterwarnings("ignore")

def supervised_model_training(x_train, y_train, x_test, y_test, model_name):
    
    """
    Trains and evaluates commonly used ML models
      
    Inputs:
    1) x_train -> indepedent features of training dataset
    2) y_train -> dependent feature of training dataset
    3) x_test -> independent features of testing dataset
    4) y_test -> dependent feature of testing dataset 
    5) model_name -> name of ML model to be used
      
      
    Outputs:
    1) List of metrics containing accuracy, auc and f1-score of trained ML model as achieved on test-set.
    
    """
    
    # Selecting the model
    # classifiers=["LR","SVM","MLP","RF","XGB","HGBT","SymReg","RuleFit"]
    if model_name == 'LR':
      model  = LogisticRegression(random_state=42,max_iter=500) 
    elif model_name == 'SVM':
      model  = svm.SVC(random_state=42,probability=True)
    elif model_name == "MLP":
      model = MLPClassifier(random_state=42,max_iter=100)
    elif model_name == 'RF':      
      model = RandomForestClassifier(random_state=42)
    elif model_name == 'XGB':
      model = XGBClassifier(random_state=42)
    elif model_name == 'HGBT':
      model = HistGradientBoostingClassifier(random_state=42)
      
    # Fitting the model and computing predictions on test data
    model.fit(x_train, y_train)
    y_pred_prob = model.predict_proba(x_test)[:,1] 
    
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

    # f1_score = metrics.precision_recall_fscore_support(y_test,pred)[2].mean()
    #return [acc, auc, f1_score,specificity,sensitivity] 
    return [best_accuracy, auc,best_specificity,best_sensitivity] 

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

scaler="MinMax"
classifiers=["LR","SVM","MLP","RF","XGB","HGBT"]
# Loading the real dataset
data_real = pd.read_csv(real_path,index_col=0).to_numpy()
data_dim = data_real.shape[1]
y_train_real = data_real[:,-1]
X_train_real = data_real[:,:data_dim-1]

data_test = pd.read_csv(val_path,index_col=0).to_numpy()
y_test_real = data_test[:,-1]
X_test_real = data_test[:,:data_dim-1]

data_smote = pd.read_csv(smote_path,index_col=0).to_numpy()
y_train_smote = data_smote[:,-1]
X_train_smote = data_smote[:,:data_dim-1]

data_fake  = pd.read_csv(fake_path,index_col=0).to_numpy()
# Spliting synthetic data to obtain correponding synthetic training dataset
y_train_fake = data_fake[:,-1]
X_train_fake = data_fake[:,:data_dim-1]

data_sds  = pd.read_csv(sds_path,index_col=0).to_numpy()
y_train_sds = data_sds[:,-1]
X_train_sds = data_sds[:,:data_dim-1]

# Selecting scaling method
if scaler=="MinMax":
  scaler_real = MinMaxScaler()
else:
  scaler_real = StandardScaler()

# Scaling the independent features of train and test datasets   
# scaler_real.fit(np.vstack((X_train_real,X_test_real)))
# X_train_real_scaled = scaler_real.transform(X_train_real)
# X_test_real_scaled = scaler_real.transform(X_test_real)
# X_train_smote_scaled = scaler_real.transform(X_train_smote)
# X_train_fake_scaled = scaler_real.transform(X_train_fake)
# X_train_sds_scaled = scaler_real.transform(X_train_sds)

X_train_real_scaled = X_train_real
X_test_real_scaled = X_test_real
X_train_smote_scaled = X_train_smote
X_train_fake_scaled = X_train_fake
X_train_sds_scaled = X_train_sds

# Computing metrics across ML models trained using real training data on real test data
all_real_results = []
for classifier in classifiers:
    real_results = supervised_model_training(X_train_real_scaled,y_train_real,X_test_real_scaled,y_test_real,classifier)
    all_real_results.append(real_results)
 
all_smote_results = []
for classifier in classifiers:
    smote_results = supervised_model_training(X_train_smote_scaled,y_train_smote,X_test_real_scaled,y_test_real,classifier)
    all_smote_results.append(smote_results)

all_fake_results = []
for classifier in classifiers:
    fake_results = supervised_model_training(X_train_fake_scaled,y_train_fake,X_test_real_scaled,y_test_real,classifier)
    all_fake_results.append(fake_results)
    
all_sds_results = []
for classifier in classifiers:
    sds_results = supervised_model_training(X_train_sds_scaled,y_train_sds,X_test_real_scaled,y_test_real,classifier)
    all_sds_results.append(sds_results)

# Returning the final avg difference between metrics of ML models trained using real vs synthetic datasets. 
diff_results = pd.concat([pd.DataFrame(all_real_results),
                          pd.DataFrame(all_smote_results),
                          pd.DataFrame(all_fake_results),
                          pd.DataFrame(all_sds_results)])
diff_results.columns = ["Acc","AUC","Spe","Sen"]
result_df  = diff_results
# List of models
result_df["model"] = classifiers * 4
result_df["TrainingSet"] = ["Ori"]*len(classifiers) + ["smote"]*len(classifiers) + ["syn"]*len(classifiers) + ["sds"]*len(classifiers) 

result_df = (
    result_df
    .set_index(["model", "TrainingSet"])      # multi-index by model & dataset
    .unstack("TrainingSet")                   # pivot to wide format by dataset
)

#%%
result_df.to_csv('model_val_results_20250305.csv')

#%%
result_df.to_csv('model_val_results_comp_20250305.csv')

#%%
result_df_comp = result_df