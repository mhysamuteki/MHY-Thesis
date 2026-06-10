import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib import rcParams


rcParams['font.sans-serif'] = ['SimHei']  
rcParams['axes.unicode_minus'] = False 


features = ['IVIGDay', 'FeverDay', 'LabTestDay', 'Limbs', 'UN', 'PDW1', 'Conduction block', 
           'r-GT', 'WBC1', 'IDIL', 'PCT1', 'DBIL', 'RDW-SD1']


df = pd.read_csv('feature_interactions_comprehensive_20251016_103332.csv')


if 'feature1' in df.columns and 'feature2' in df.columns and 'normalized_sync' in df.columns:
   
    n_features = len(features)
    relation_matrix = np.zeros((n_features, n_features))
    
   
    feature_to_index = {feature: i for i, feature in enumerate(features)}
    
    for _, row in df.iterrows():
        feat1 = row['feature1']
        feat2 = row['feature2']
        sync_value = row['normalized_sync']
        
        if feat1 in feature_to_index and feat2 in feature_to_index:
            i = feature_to_index[feat1]
            j = feature_to_index[feat2]
            relation_matrix[i, j] = sync_value
            relation_matrix[j, i] = sync_value 
    np.fill_diagonal(relation_matrix, 1)

elif df.shape[0] == len(features) and df.shape[1] == len(features):
    relation_matrix = df.values
    
    if set(df.columns) == set(features):
        relation_matrix = df[features].loc[features].values

else:
    print("数据格式不匹配，请检查CSV文件结构")
    

def normalize_matrix(matrix):   
    min_val = matrix.min()
    max_val = matrix.max()
    if max_val == min_val:  
        return np.ones_like(matrix) * 0.5
    normalized = (matrix - min_val) / (max_val - min_val)
    return normalized


normalized_matrix = normalize_matrix(relation_matrix)

plt.figure(figsize=(18, 16))


heatmap = sns.heatmap(normalized_matrix, 
                      xticklabels=features,
                      yticklabels=features,
                      cmap='coolwarm',  
                      center=0.5,     
                      annot=False,   
                      cbar_kws={'label': '归一化关系强度\n(越红表示关系越强，越蓝表示关系越弱)', 'shrink': 0.8},
                      square=True,    
                      linewidths=0.5, 
                      linecolor='white')  

plt.title('特征交互关系强度热力图 (越高越红，越低越蓝)', fontsize=18, fontweight='bold', pad=25)
plt.xlabel('特征', fontsize=14)
plt.ylabel('特征', fontsize=14)


plt.xticks(rotation=45, ha='right', fontsize=10)
plt.yticks(rotation=0, fontsize=10)

cbar = heatmap.collections[0].colorbar
cbar.ax.tick_params(labelsize=10)
cbar.ax.yaxis.label.set_size(12)


plt.tight_layout()


plt.show()

print(f"原始数据统计信息:")
print(f"最小值: {relation_matrix.min():.3f}")
print(f"最大值: {relation_matrix.max():.3f}")
print(f"平均值: {relation_matrix.mean():.3f}")

print(f"\n归一化后数据统计信息:")
print(f"最小值: {normalized_matrix.min():.3f}")
print(f"最大值: {normalized_matrix.max():.3f}")
print(f"平均值: {normalized_matrix.mean():.3f}")