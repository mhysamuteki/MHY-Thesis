import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
import seaborn as sns

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

def load_and_preprocess_data(file_path, target_column='IVIG'):
    """加载数据并分离特征和目标变量"""
    data = pd.read_csv(file_path)
    
    # 检查目标列是否存在
    if target_column in data.columns:
        features = data.drop(columns=[target_column])
        labels = data[target_column]
    else:
        features = data
        labels = None
    
    return features, labels

# 加载原始数据和生成数据
print("Loading data...")
original_features, original_labels = load_and_preprocess_data("data/muti_train.csv")
gen1_features, gen1_labels = load_and_preprocess_data("data/generated_combined_data.csv")
gen2_features, gen2_labels = load_and_preprocess_data("data/IVIG_fake_0.csv")
gen3_features, gen3_labels = load_and_preprocess_data("data/diffusion_generated_combined_data.csv")
gen4_features, gen4_labels = load_and_preprocess_data("data/multi_syn_middle_padding.csv")

# 数据标准化diffusion_generated_combined_data
scaler = StandardScaler()
original_scaled = scaler.fit_transform(original_features)

print(f"Original data shape: {original_scaled.shape}")

# 对每个生成数据集进行随机抽样
def sample_generated_data(gen_data, gen_labels, sample_size=1500, random_state=42):
    """从生成数据中随机抽样"""
    n_samples = len(gen_data)
    
    if n_samples <= sample_size:
        print(f"警告: 生成数据只有 {n_samples} 个样本，使用全部数据")
        return gen_data, gen_labels
    else:
        # 随机抽样
        np.random.seed(random_state)
        indices = np.random.choice(n_samples, sample_size, replace=False)
        
        if isinstance(gen_data, pd.DataFrame):
            sampled_data = gen_data.iloc[indices]
        else:
            sampled_data = gen_data[indices]
        
        if gen_labels is not None:
            if isinstance(gen_labels, pd.Series):
                sampled_labels = gen_labels.iloc[indices]
            else:
                sampled_labels = gen_labels[indices]
        else:
            sampled_labels = None
            
        print(f"从 {n_samples} 个样本中随机抽取 {sample_size} 个样本")
        return sampled_data, sampled_labels

# 对每个生成数据集进行抽样
sample_size = 1500
print(f"\n对每个生成数据集随机抽取 {sample_size} 个样本...")

gen1_sampled, gen1_labels_sampled = sample_generated_data(gen1_features, gen1_labels, sample_size)
gen2_sampled, gen2_labels_sampled = sample_generated_data(gen2_features, gen2_labels, sample_size)
gen3_sampled, gen3_labels_sampled = sample_generated_data(gen3_features, gen3_labels, sample_size)
gen4_sampled, gen4_labels_sampled = sample_generated_data(gen4_features, gen4_labels, sample_size)

# 使用相同的scaler转换抽样后的数据
gen1_scaled = scaler.transform(gen1_sampled)
gen2_scaled = scaler.transform(gen2_sampled)
gen3_scaled = scaler.transform(gen3_sampled)
gen4_scaled = scaler.transform(gen4_sampled)

print(f"\n抽样后数据形状:")
print(f"Generated data 1 shape: {gen1_scaled.shape}")
print(f"Generated data 2 shape: {gen2_scaled.shape}")
print(f"Generated data 3 shape: {gen3_scaled.shape}")
print(f"Generated data 4 shape: {gen4_scaled.shape}")

def perform_tsne_comparison(original_data, gen_data, original_labels=None, gen_labels=None, 
                           title="Comparison", sample_original=False, original_sample_size=2500):
    """执行t-SNE并返回结果"""
    
    # 如果需要，对原始数据也进行抽样
    if sample_original and len(original_data) > original_sample_size:
        np.random.seed(42)
        original_indices = np.random.choice(len(original_data), original_sample_size, replace=False)
        original_data_used = original_data[original_indices]
        if original_labels is not None:
            if isinstance(original_labels, pd.Series):
                original_labels_used = original_labels.iloc[original_indices]
            else:
                original_labels_used = original_labels[original_indices]
        else:
            original_labels_used = None
        print(f"原始数据从 {len(original_data)} 个样本中抽取 {original_sample_size} 个样本")
    else:
        original_data_used = original_data
        original_labels_used = original_labels
    
    combined_data = np.vstack((original_data_used, gen_data))
    
    # 创建标签数组
    if original_labels_used is not None and gen_labels is not None:
        if isinstance(original_labels_used, pd.Series):
            original_labels_array = original_labels_used.values
        else:
            original_labels_array = original_labels_used
            
        if isinstance(gen_labels, pd.Series):
            gen_labels_array = gen_labels.values
        else:
            gen_labels_array = gen_labels
            
        combined_labels = np.hstack((original_labels_array, gen_labels_array))
        data_type = np.array(['Real'] * len(original_data_used) + ['Synthetic'] * len(gen_data))
    else:
        combined_labels = np.array([0] * len(original_data_used) + [1] * len(gen_data))
        data_type = np.array(['Real'] * len(original_data_used) + ['Synthetic'] * len(gen_data))
    
    print(f"Performing t-SNE for {title} (总样本数: {len(combined_data)})...")
    
    # 修复TSNE参数问题
    try:
        # 新版本scikit-learn使用max_iter
        tsne = TSNE(n_components=2, random_state=42, perplexity=30, max_iter=1000)
    except TypeError:
        try:
            # 旧版本使用n_iter
            tsne = TSNE(n_components=2, random_state=42, perplexity=30, n_iter=1000)
        except TypeError:
            # 最简参数
            tsne = TSNE(n_components=2, random_state=42, perplexity=30)
    
    tsne_results = tsne.fit_transform(combined_data)
    
    # 创建结果DataFrame
    result_df = pd.DataFrame({
        'TSNE1': tsne_results[:, 0],
        'TSNE2': tsne_results[:, 1],
        'Data_Type': data_type,
        'Class': combined_labels
    })
    
    return result_df

# 执行t-SNE分析
print("\nPerforming t-SNE analysis with sampled data...")
tsne_results1 = perform_tsne_comparison(original_scaled, gen1_scaled, original_labels, gen1_labels_sampled, "WGAN-GP")
tsne_results2 = perform_tsne_comparison(original_scaled, gen2_scaled, original_labels, gen2_labels_sampled, "CTAB-GAN") 
tsne_results3 = perform_tsne_comparison(original_scaled, gen3_scaled, original_labels, gen3_labels_sampled, "Diffusion")
tsne_results4 = perform_tsne_comparison(original_scaled, gen4_scaled, original_labels, gen4_labels_sampled, "Distil-GPT2")

# 绘制可视化图形 - 按数据类型着色
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
axes = axes.flatten()

# 定义颜色方案
real_color = '#1f77b4'  # 蓝色
syn_color = '#ff7f0e'   # 橙色

# 第一张图 - 按数据类型着色
tsne_datasets = [tsne_results1, tsne_results2, tsne_results3, tsne_results4]
titles = ['WGAN-GP', 'CTAB-GAN', 'Diffusion', 'Distil-GPT2']

for i, (tsne_data, title) in enumerate(zip(tsne_datasets, titles)):
    # 按数据类型着色
    real_data = tsne_data[tsne_data['Data_Type'] == 'Real']
    syn_data = tsne_data[tsne_data['Data_Type'] == 'Synthetic']
    
    axes[i].scatter(real_data['TSNE1'], real_data['TSNE2'], 
                   c=real_color, label='Real Data', alpha=0.6, s=20)
    axes[i].scatter(syn_data['TSNE1'], syn_data['TSNE2'], 
                   c=syn_color, label='Synthetic Data', alpha=0.6, s=20)
    axes[i].set_title(f'{title}\n(Real: {len(real_data)}, Synthetic: {len(syn_data)})', 
                     fontsize=14, fontweight='bold')
    axes[i].legend()
    axes[i].grid(True, alpha=0.3)
    axes[i].set_xlabel('t-SNE 1')
    axes[i].set_ylabel('t-SNE 2')

plt.tight_layout()
plt.savefig('tsne_comparison_sampled_by_datatype.png', dpi=300, bbox_inches='tight')
plt.show()

# 第二组图 - 按类别着色（如果标签可用）
if original_labels is not None:
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    axes = axes.flatten()
    
    # 定义类别颜色和标记
    class_colors = {0: '#2ca02c', 1: '#d62728'}  # 绿色和红色
    
    for i, (tsne_data, title) in enumerate(zip(tsne_datasets, titles)):
        # 清空轴
        axes[i].clear()
        
        # 按类别着色，用形状区分真实和合成数据
        markers = {'Real': 'o', 'Synthetic': 's'}  # 圆形表示真实，方形表示合成
        
        for data_type in ['Real', 'Synthetic']:
            subset = tsne_data[tsne_data['Data_Type'] == data_type]
            for class_val in [0, 1]:
                class_subset = subset[subset['Class'] == class_val]
                if len(class_subset) > 0:
                    marker = markers[data_type]
                    color = class_colors[class_val]
                    label = f'{data_type} Class {class_val}'
                    
                    axes[i].scatter(class_subset['TSNE1'], class_subset['TSNE2'],
                                  c=[color], marker=marker, 
                                  label=label, alpha=0.6, s=20)
        
        axes[i].set_title(f'{title} - Class Distribution', fontsize=14, fontweight='bold')
        axes[i].grid(True, alpha=0.3)
        axes[i].set_xlabel('t-SNE 1')
        axes[i].set_ylabel('t-SNE 2')
        
        # 为了避免图例过于复杂，只在第一个图中显示完整图例
        if i == 0:
            axes[i].legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    
    plt.tight_layout()
    plt.savefig('tsne_comparison_sampled_by_class.png', dpi=300, bbox_inches='tight')
    plt.show()

# 计算并显示统计信息
print("\n" + "="*60)
print("t-SNE 分析统计信息 (基于抽样数据)")
print("="*60)

for i, (tsne_data, title) in enumerate(zip(tsne_datasets, titles)):
    real_data = tsne_data[tsne_data['Data_Type'] == 'Real']
    syn_data = tsne_data[tsne_data['Data_Type'] == 'Synthetic']
    
    # 计算中心点
    real_center = real_data[['TSNE1', 'TSNE2']].mean()
    syn_center = syn_data[['TSNE1', 'TSNE2']].mean()
    center_distance = np.sqrt(((real_center - syn_center) ** 2).sum())
    
    # 计算分布范围
    real_std = real_data[['TSNE1', 'TSNE2']].std().mean()
    syn_std = syn_data[['TSNE1', 'TSNE2']].std().mean()
    
    print(f"\n{title}:")
    print(f"  Real data: {len(real_data):>4} samples")
    print(f"  Synthetic: {len(syn_data):>4} samples")
    print(f"  Center distance: {center_distance:.4f}")
    print(f"  Real data std: {real_std:.4f}")
    print(f"  Synthetic std: {syn_std:.4f}")
    
    # 类别分布（如果可用）
    if original_labels is not None:
        real_class_0 = len(real_data[real_data['Class'] == 0])
        real_class_1 = len(real_data[real_data['Class'] == 1])
        syn_class_0 = len(syn_data[syn_data['Class'] == 0])
        syn_class_1 = len(syn_data[syn_data['Class'] == 1])
        
        print(f"  Real class distribution: 0={real_class_0}, 1={real_class_1}")
        print(f"  Syn class distribution:  0={syn_class_0}, 1={syn_class_1}")

# 保存抽样后的t-SNE结果
tsne_results1.to_csv('tsne_ctgan_sampled_results.csv', index=False)
tsne_results2.to_csv('tsne_gpt2_sampled_results.csv', index=False) 
tsne_results3.to_csv('tsne_dialogpt_sampled_results.csv', index=False)
tsne_results4.to_csv('tsne_diffusion_sampled_results.csv', index=False)

print(f"\n所有抽样t-SNE结果已保存到CSV文件")
print(f"每个生成数据集已随机抽取 {sample_size} 个样本进行分析")