#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Jan 13 15:46:10 2025

@author: Syaoran
"""
import numpy as np
import pandas as pd

from matplotlib import rcParams

# Set the font to SimHei (or another Chinese font)
rcParams['font.family'] = ['Heiti']  # Replace with your font name if necessary
rcParams['axes.unicode_minus'] = False  # To display the minus sign correctly


# Load your data
file_path = "data/IVIG_feature_selected2.xlsx"  # Replace with your file path
data = pd.read_excel(file_path)

# Target column and feature columns
target_col = data.columns[-1]  # Assuming the last column is the target
feature_cols = data.columns[:-1]

# Initialize summary dictionary
summary = []

# Function to compute metrics for binary features
def summarize_binary(column, df):
    valid_data = df[column].dropna()  # Ignore missing values
    pos_count = (valid_data == 1).sum()
    pos_ratio = (pos_count / len(valid_data)) * 100
    missing_count = len(df) - len(valid_data)
    missing_ratio = (missing_count / len(df)) * 100
    return pos_count, pos_ratio, missing_count, missing_ratio

# Function to compute metrics for float features
def summarize_float(column, df):
    valid_data = df[column].dropna()  # Ignore missing values
    median = valid_data.median()
    q1 = valid_data.quantile(0.25)
    q3 = valid_data.quantile(0.75)
    missing_count = len(df) - len(valid_data)
    missing_ratio = (missing_count / len(df)) * 100
    return median, q1, q3, missing_count, missing_ratio

for group, group_name in [(data, "All Samples"), 
                          (data[data[target_col] == 1], "IVIG-Res"), 
                          (data[data[target_col] == 0], "Non-IVIG-Res")]:
    count = group.shape[0]
    summary.append([group_name, 'CohortSize', "Binary", f"{count}"])

# Loop through each feature
for column in feature_cols:
    feature_type = "Binary" if pd.api.types.is_numeric_dtype(data[column]) and data[column].nunique() == 2 else "Float"
    for group, group_name in [(data, "All Samples"), 
                              (data[data[target_col] == 1], "IVIG-Res"), 
                              (data[data[target_col] == 0], "Non-IVIG-Res")]:
        if feature_type == "Binary":
            pos_count, pos_ratio, missing_count, missing_ratio = summarize_binary(column, group)
            summary.append([group_name, column, feature_type, f"{pos_count} ({pos_ratio:.1f}%)", f"{missing_ratio:.1f}%"])
        elif feature_type == "Float":
            median, q1, q3, missing_count, missing_ratio = summarize_float(column, group)
            summary.append([group_name, column, feature_type, f"{median:.2f} ({q1:.2f}, {q3:.2f})", f"{missing_ratio:.1f}%"])

# Convert summary to DataFrame
summary_df = pd.DataFrame(summary, columns=["Group", "Feature", "Type", "Metric", "Missing Ratio"])

# Pivot the table for better readability
summary_pivot = summary_df.pivot(index="Feature", columns="Group", values=["Metric", "Missing Ratio"])

# summary_pivot.to_excel("ivig_feature_summary.xlsx")
#print("Summary table has been saved to 'ivig_feature_summary.xlsx'.")

#%%
negative_features = []

for column in data.columns:
    if pd.api.types.is_numeric_dtype(data[column]):  # Check if column is numeric
        if (data[column] < 0).any():  # Check if any negative values exist
            negative_features.append(column)

# Display features with negative values
if negative_features:
    print("Features containing negative values:")
    for feature in negative_features:
        print(f"- {feature}")
else:
    print("No features contain negative values.")
    
# Features containing negative values:
# - ALB-dNLR
# - ALBI
#%%%
data['ALB-dNLR'] = data['ALB-dNLR']/10

# Apply sigmoid transformation to these features
for feature in negative_features:
    data[feature] = 1 / (1 + np.exp(-data[feature])) 
print("Sigmoid transformation applied to features containing negative values.")

#%%
feature_summary = pd.read_excel('ivig_feature_anno.xlsx',sheet_name='feature_anno')

feature_trim = feature_summary[feature_summary['缺失率']<=0.4]

composite_feature = list(feature_trim[feature_trim['是否为复合指标']=='是'][['缩写']].values.ravel())
continuous_features = list(feature_trim[feature_trim['备注']!='binary'][['缩写']].values.ravel())
binary_features = list(feature_trim[feature_trim['备注']=='binary'][['缩写']].values.ravel())
target_label = 'IVIG抵抗1是0否'

#%% 

from sklearn.impute import KNNImputer
from sklearn.preprocessing import MinMaxScaler

uni_continuous_features = [item for item in continuous_features if item not in composite_feature]

# continuous_features.remove('RDW-CV1')
# continuous_features.remove('RDW-SD1')
# continuous_features.remove('PLT1')
# continuous_features.remove('IDIL')
#%% opt1 Fill all missing values with -1
# X_filled = data.fillna(-1, inplace=False)

#%%
import pandas as pd

# Assuming your dataframe is named df
column_mapping = {
    "性别1男0女": "Sex","年龄": "Age","体重": "Weight","入院时发热天数": "FeverDay",
    "首次IVIG使用为发热第几天": "IVIGDay",
    "丙球前的实验室检查为发热的第几天": "LabTestDay",
    "初始使用阿司匹林使用为发热第几天": "AspirinDay",
    "发热5天以上，抗生素治疗无效1是0否": "Antibiotic",
    "口唇改变": "Lips","四肢": "Limbs","小便常规0正常1不正常": "UrineR",
    "是否有呼吸系统表现0无1有": "RespSys",
    "是否有消化系统症状0无1有": "DigeSys",
    "是否有神经系统症状0无1有": "NervSys",
    "是否有肌肉系统表现0无1有": "MuscSys",
    "淋巴结": "LymphSym",
    "皮疹": "Rash",
    "结膜充血": "Conj",
    "ALB-dNLR": "ALB-dNLR",
    "L1": "L1",
    "N1": "N1",
    "丙球冲击前WBC1": "WBC",
    "CALLY": "CALLY",
    "CRP1": "CRP",
    "HGB1": "HGB",
    "PLT1": "PLT",
    "RPR": "RPR",
    "HCT1": "HCT",
    "RBC1": "RBC",
    "RDW-CV1": "RDW-CV",
    "RDW-SD1": "RDW-SD",
    "MPV1": "MPV",
    "PCT1": "PCT",
    "PDW1": "PDW",
    "PVR": "PVR",
    "P-LCR1": "P-LCR",
    "ALT": "ALT",
    "AST": "AST",
    "ALB": "ALB",
    "B/A": "BA",
    "CAR": "CAR",
    "CLI": "CLI",
    "ALBI": "ALBI",
    "TB": "TB",
    "LDH": "LDH",
    "GLB": "GLB",
    "Cr": "Cr",
    "UN": "UN",
    "P": "P",
    "Ca": "Ca",
    "K": "K",
    "Na": "Na",
    "Cl": "Cl",
    "Mg": "Mg",
    "r-GT": "r-GT",
    "DBIL": "DBIL",
    "ESR1": "ESR",
    "IDIL": "IDIL",
    "AISI": "AISI",
    "ANC1": "ANC",
    "Lym1": "Lym",
    "MLP": "MLP",
    "MPVLR": "MPVLR",
    "NMLR": "NMLR",
    "PLR": "PLR",
    "SIRI": "SIRI",
    "SII": "SII",
    "Mo1": "Mo",
    'IVIG抵抗1是0否': "Label",
}


#%% opt2 Fill all missing values using KNN
from sklearn.impute import KNNImputer
from sklearn.preprocessing import MinMaxScaler
imputer = KNNImputer(n_neighbors=10, weights="uniform")

# X_filled = pd.DataFrame(imputer.fit_transform(data.loc[:,binary_features+continuous_features]), columns=binary_features+continuous_features)
X_filled = pd.DataFrame(imputer.fit_transform(data.loc[:,binary_features+uni_continuous_features]), columns=binary_features+uni_continuous_features)

X_filled['小便常规0正常1不正常'] = X_filled['小便常规0正常1不正常'].round().astype(int)
y = data.loc[:,target_label]

data_filled = pd.concat([X_filled,y],axis=1)

data_filled = data_filled.rename(columns=column_mapping)

data_filled.to_csv('data/data_filled_20250208.csv')

X_filled = data_filled[data_filled.columns[:-1]]
y = data_filled.loc[:,'Label']

#%%
from sklearn.model_selection import train_test_split
from collections import Counter
X_train_ori, X_val, y_train_ori, y_val = train_test_split(X_filled, y, test_size=0.3, random_state=42)
print("ori train set:",Counter(y_train_ori))
print("val set:",Counter(y_val))

ori_train_data = pd.concat([X_train_ori,y_train_ori],axis=1)
ori_train_data = ori_train_data.reset_index()
ori_train_data.to_csv('data/ori_train_data_20250208.csv')

val_data = pd.concat([X_val,y_val],axis=1)
val_data = val_data.reset_index()
val_data.to_csv('data/val_data_20250208.csv')

#%%
from imblearn.over_sampling import SMOTENC

binary_feature_code = [column_mapping[chn_name] for chn_name in binary_features ]

smote_nc = SMOTENC(categorical_features=binary_feature_code, random_state=42)
X_train_smoted, y_train_smoted = smote_nc.fit_resample(X_train_ori, y_train_ori)
print("smoted train set:",Counter(y_train_smoted))

data_smoted = pd.concat([X_train_smoted,y_train_smoted],axis=1)
data_smoted.to_csv('data/train_smoted_20250208.csv')

