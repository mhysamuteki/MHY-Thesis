from config import Config
from multimodel import MultimodalModel
from dataloader import MultimodalDataset
from feature import extract_vsn_attention_final, analyze_attention_weights, save_attention_results, visualize_top_features
import torch
import pandas as pd
import numpy as np
import torch.nn as nn
from config import Config
from multimodel import MultimodalModel
from dataloader import MultimodalDataset
import datetime
from itertools import combinations
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

def extract_and_analyze_interactions():
    """
    主函数：提取注意力权重并分析特征交互
    """
    device = Config.device
    model_path = 'best_swin_model.pth'
    
    print("🚀 开始提取VSN注意力权重和特征交互分析...")
    
    # 加载测试数据
    test_df = pd.read_csv(Config.test_table_path)
    test_dataset = MultimodalDataset(test_df, Config.test_image_dir, is_train=False)
    
    def collate_fn(batch):
        tables = {k: torch.stack([item['table'][k] for item in batch]) 
                 for k in batch[0]['table'].keys()}
        ecg_leads = torch.stack([item['ecg_leads'] for item in batch])
        labels = torch.cat([item['label'] for item in batch])
        has_image = torch.cat([item['has_image'] for item in batch])
        original_indices = [item['original_index'] for item in batch]
        return {
            'table': tables, 
            'ecg_leads': ecg_leads, 
            'label': labels, 
            'has_image': has_image,
            'original_index': original_indices
        }
    
    test_loader = torch.utils.data.DataLoader(
        test_dataset, 
        batch_size=4,
        collate_fn=collate_fn,
        shuffle=False
    )
    
    # 提取注意力权重
    attention_weights, sample_indices = extract_vsn_attention_final(
        model_path, test_loader, device
    )
    
    # 分析结果
    if attention_weights.shape[1] == len(Config.FEATURE_NAMES):
        print("\n🎉 VSN注意力权重提取成功!")
        
        # 1. 分析单个特征重要性
        print("\n" + "="*60)
        print("单个特征重要性分析")
        print("="*60)
        ranking = analyze_attention_weights(attention_weights, Config.FEATURE_NAMES)
        visualize_top_features(ranking)
        
        # 2. 分析特征交互
        print("\n" + "="*60)
        print("特征交互分析")
        print("="*60)
        feature_interactions = calculate_feature_interactions(
            attention_weights, Config.FEATURE_NAMES, top_k=20
        )
        
        # 3. 特征聚类分析
        print("\n" + "="*60)
        print("特征聚类分析")
        print("="*60)
        clusters, cluster_labels = calculate_feature_clusters(
            attention_weights, Config.FEATURE_NAMES, n_clusters=5
        )
        
        # 4. 保存综合结果
        saved_files = save_comprehensive_results(
            attention_weights, Config.FEATURE_NAMES, feature_interactions, clusters, top_k=50
        )
        
        # 5. 可视化
        try:
            visualize_comprehensive_analysis(
                attention_weights, Config.FEATURE_NAMES, feature_interactions, clusters, top_k=15
            )
        except Exception as e:
            print(f"⚠️ 可视化失败: {e}")
        
        print(f"\n✅ 所有分析完成! 结果文件:")
        for file_type, file_path in saved_files.items():
            if file_path:
                print(f"   - {file_type}: {file_path}")
                
    else:
        print(f"\n❌ 提取失败: 期望 {len(Config.FEATURE_NAMES)} 个特征, 实际 {attention_weights.shape[1]} 个")

def calculate_feature_interactions(attention_weights, feature_names, top_k=20):
    """
    基于注意力权重计算特征交互
    """
    print(f"\n计算特征交互 (共{len(list(combinations(range(len(feature_names)), 2)))}个特征对)...")
    
    n_samples, n_features = attention_weights.shape
    
    # 计算多种交互指标
    feature_interactions = []
    
    for i, j in tqdm(combinations(range(n_features), 2), 
                     desc="计算特征交互", total=len(list(combinations(range(n_features), 2)))):
        feature1 = feature_names[i]
        feature2 = feature_names[j]
        
        weights1 = attention_weights[:, i]
        weights2 = attention_weights[:, j]
        
        # 1. 归一化协同分数
        mean1, mean2 = np.mean(weights1), np.mean(weights2)
        normalized_sync = np.mean(weights1 * weights2) / (mean1 * mean2 + 1e-8)
        
        # 2. 共关注概率
        threshold1 = np.percentile(weights1, 75)
        threshold2 = np.percentile(weights2, 75)
        co_attention_prob = np.mean((weights1 > threshold1) & (weights2 > threshold2))
        
        # 3. 互信息估计
        mi_estimate = estimate_mutual_information(weights1, weights2)
        
        # 4. 排名相关性
        try:
            from scipy.stats import spearmanr
            spearman_corr, _ = spearmanr(weights1, weights2)
            if np.isnan(spearman_corr):
                spearman_corr = 0
        except:
            spearman_corr = 0
        
        # 5. 协同变化模式
        std1, std2 = np.std(weights1), np.std(weights2)
        co_variation = np.mean((weights1 - mean1) * (weights2 - mean2)) / (std1 * std2 + 1e-8)
        
        # 6. 联合重要性
        joint_importance = np.mean(weights1 * weights2)
        
        # 综合交互分数
        composite_score = (
            normalized_sync + 
            co_attention_prob + 
            mi_estimate + 
            abs(spearman_corr) + 
            abs(co_variation) + 
            joint_importance
        ) / 6
        
        feature_interactions.append({
            'feature1': feature1,
            'feature2': feature2,
            'normalized_sync': normalized_sync,
            'co_attention_prob': co_attention_prob,
            'mutual_information': mi_estimate,
            'spearman_correlation': spearman_corr,
            'co_variation': co_variation,
            'joint_importance': joint_importance,
            'composite_score': composite_score
        })
    
    # 按综合分数排序
    feature_interactions.sort(key=lambda x: x['composite_score'], reverse=True)
    
    # 显示结果
    print(f"\nTop-{top_k} 特征交互对:")
    print("-" * 120)
    print(f"{'排名':<4} {'特征对':<25} {'归一化协同':<12} {'共关注概率':<12} {'互信息':<10} {'综合分数':<10} {'模式':<15}")
    print("-" * 120)
    
    for idx, interaction in enumerate(feature_interactions[:top_k]):
        feature_pair = f"{interaction['feature1'][:10]}-{interaction['feature2'][:10]}"
        pattern = classify_interaction_pattern(interaction)
        
        print(f"{idx+1:<4} {feature_pair:<25} "
              f"{interaction['normalized_sync']:<12.4f} "
              f"{interaction['co_attention_prob']:<12.4f} "
              f"{interaction['mutual_information']:<10.4f} "
              f"{interaction['composite_score']:<10.4f} "
              f"{pattern:<15}")
    
    return feature_interactions

def estimate_mutual_information(x, y, bins=20):
    """
    估计两个连续变量之间的互信息
    """
    try:
        # 离散化
        x_discrete = np.digitize(x, np.linspace(np.min(x), np.max(x), bins))
        y_discrete = np.digitize(y, np.linspace(np.min(y), np.max(y), bins))
        
        # 计算联合分布
        joint_prob, _, _ = np.histogram2d(x_discrete, y_discrete, bins=bins, density=True)
        joint_prob += 1e-10  # 避免log(0)
        
        # 计算边缘分布
        x_prob = np.sum(joint_prob, axis=1)
        y_prob = np.sum(joint_prob, axis=0)
        
        # 计算互信息
        mi = 0
        for i in range(bins):
            for j in range(bins):
                if joint_prob[i, j] > 0 and x_prob[i] > 0 and y_prob[j] > 0:
                    mi += joint_prob[i, j] * np.log(joint_prob[i, j] / (x_prob[i] * y_prob[j]))
        
        return mi
    except:
        return 0.0

def classify_interaction_pattern(interaction):
    """
    基于注意力模式分类交互类型
    """
    sync = interaction['normalized_sync']
    co_attention = interaction['co_attention_prob']
    mi = interaction['mutual_information']
    correlation = abs(interaction['spearman_correlation'])
    
    if sync > 2.0 and co_attention > 0.3:
        return "强协同关注"
    elif mi > 0.1 and correlation > 0.5:
        return "统计相关"
    elif co_attention > 0.2:
        return "频繁共关注"
    elif sync > 1.5:
        return "中度协同"
    else:
        return "弱交互"

def calculate_feature_clusters(attention_weights, feature_names, n_clusters=5):
    """
    基于注意力模式对特征进行聚类
    """
    try:
        from sklearn.cluster import KMeans
        from sklearn.preprocessing import StandardScaler
        from sklearn.metrics import silhouette_score
        
        print(f"\n特征聚类分析 (k={n_clusters}):")
        print("-" * 50)
        
        # 标准化数据
        scaler = StandardScaler()
        scaled_weights = scaler.fit_transform(attention_weights.T)
        
        # K-means聚类
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        cluster_labels = kmeans.fit_predict(scaled_weights)
        
        # 计算轮廓系数
        silhouette_avg = silhouette_score(scaled_weights, cluster_labels)
        print(f"轮廓系数: {silhouette_avg:.4f}")
        
        # 组织聚类结果
        clusters = {}
        for i, cluster_id in enumerate(cluster_labels):
            if cluster_id not in clusters:
                clusters[cluster_id] = []
            clusters[cluster_id].append({
                'feature': feature_names[i],
                'attention_mean': attention_weights[:, i].mean(),
                'attention_std': attention_weights[:, i].std()
            })
        
        # 打印聚类结果
        for cluster_id, features in clusters.items():
            print(f"\n聚类 {cluster_id + 1} (共{len(features)}个特征):")
            features.sort(key=lambda x: x['attention_mean'], reverse=True)
            for feat in features[:8]:  # 显示前8个特征
                print(f"  {feat['feature']:<20} 平均注意力: {feat['attention_mean']:.4f} ± {feat['attention_std']:.4f}")
        
        return clusters, cluster_labels
        
    except ImportError:
        print("⚠️ 未安装scikit-learn，跳过聚类分析")
        return {}, []

def save_comprehensive_results(attention_weights, feature_names, feature_interactions, clusters=None, top_k=50):
    """
    保存全面的分析结果
    """
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # 1. 保存注意力权重矩阵
    attention_df = pd.DataFrame(attention_weights, columns=feature_names)
    attention_file = f"attention_weights_{timestamp}.csv"
    attention_df.to_csv(attention_file, index=False, encoding='utf-8-sig')
    print(f"\n📊 注意力权重矩阵已保存: {attention_file}")
    
    # 2. 保存特征交互结果
    interactions_df = pd.DataFrame(feature_interactions)
    interactions_file = f"feature_interactions_comprehensive_{timestamp}.csv"
    interactions_df.to_csv(interactions_file, index=False, encoding='utf-8-sig')
    print(f"🔗 综合特征交互已保存: {interactions_file}")
    
    # 3. 保存top-k交互对
    top_interactions = feature_interactions[:top_k]
    top_df = pd.DataFrame(top_interactions)
    top_file = f"top{top_k}_interactions_{timestamp}.csv"
    top_df.to_csv(top_file, index=False, encoding='utf-8-sig')
    print(f"🏆 Top-{top_k} 交互对已保存: {top_file}")
    
    # 4. 保存特征重要性
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'mean_attention': attention_weights.mean(axis=0),
        'std_attention': attention_weights.std(axis=0)
    }).sort_values('mean_attention', ascending=False)
    
    importance_file = f"feature_importance_{timestamp}.csv"
    importance_df.to_csv(importance_file, index=False, encoding='utf-8-sig')
    print(f"⭐ 特征重要性已保存: {importance_file}")
    
    # 5. 保存聚类结果
    if clusters:
        cluster_data = []
        for cluster_id, features in clusters.items():
            for feat in features:
                cluster_data.append({
                    'cluster': cluster_id + 1,
                    'feature': feat['feature'],
                    'attention_mean': feat['attention_mean'],
                    'attention_std': feat['attention_std']
                })
        
        cluster_df = pd.DataFrame(cluster_data)
        cluster_file = f"feature_clusters_{timestamp}.csv"
        cluster_df.to_csv(cluster_file, index=False, encoding='utf-8-sig')
        print(f"📈 特征聚类结果已保存: {cluster_file}")
    
    return {
        'attention_weights': attention_file,
        'all_interactions': interactions_file,
        'top_interactions': top_file,
        'feature_importance': importance_file,
        'clusters': cluster_file if clusters else None
    }

def visualize_comprehensive_analysis(attention_weights, feature_names, feature_interactions, clusters, top_k=15):
    """
    可视化综合分析结果
    """
    try:
        import matplotlib.pyplot as plt
        import seaborn as sns
        import matplotlib.gridspec as gridspec
        
        plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False
        
        # 创建综合图表
        fig = plt.figure(figsize=(20, 16))
        gs = gridspec.GridSpec(3, 2, figure=fig)
        
        # 1. Top交互对
        ax1 = fig.add_subplot(gs[0, 0])
        top_pairs = feature_interactions[:top_k]
        pairs = [f"{x['feature1'][:8]}-\n{x['feature2'][:8]}" for x in top_pairs]
        scores = [x['composite_score'] for x in top_pairs]
        
        bars = ax1.barh(range(len(pairs)), scores, color=plt.cm.viridis(np.linspace(0, 1, len(pairs))))
        ax1.set_yticks(range(len(pairs)))
        ax1.set_yticklabels(pairs)
        ax1.set_xlabel('综合交互分数')
        ax1.set_title(f'Top-{top_k} 特征交互对')
        ax1.invert_yaxis()
        
        # 2. 交互分数分布
        ax2 = fig.add_subplot(gs[0, 1])
        composite_scores = [x['composite_score'] for x in feature_interactions[:50]]
        ax2.hist(composite_scores, bins=15, alpha=0.7, color='skyblue', edgecolor='black')
        ax2.set_xlabel('综合交互分数')
        ax2.set_ylabel('频次')
        ax2.set_title('交互分数分布')
        
        # 3. 特征重要性
        ax3 = fig.add_subplot(gs[1, 0])
        importance = attention_weights.mean(axis=0)
        top_indices = np.argsort(importance)[-15:]
        top_features = [feature_names[i] for i in top_indices]
        top_importance = importance[top_indices]
        
        ax3.barh(range(len(top_features)), top_importance, color='lightcoral')
        ax3.set_yticks(range(len(top_features)))
        ax3.set_yticklabels(top_features)
        ax3.set_xlabel('平均注意力权重')
        ax3.set_title('Top-15 重要特征')
        ax3.invert_yaxis()
        
        # 4. 交互热力图 (修复这一部分)
        ax4 = fig.add_subplot(gs[1, 1])
        
        # 修复：获取前30个交互对中涉及的所有特征，取前20个
        all_features_in_top_interactions = set()
        for inter in feature_interactions[:30]:
            all_features_in_top_interactions.add(inter['feature1'])
            all_features_in_top_interactions.add(inter['feature2'])
        
        top_features_interaction = list(all_features_in_top_interactions)[:20]
        
        # 创建交互矩阵
        interaction_matrix = np.zeros((len(top_features_interaction), len(top_features_interaction)))
        
        for i, feat1 in enumerate(top_features_interaction):
            for j, feat2 in enumerate(top_features_interaction):
                if feat1 != feat2:
                    # 查找这对特征的交互分数
                    found_score = 0
                    for inter in feature_interactions:
                        if (inter['feature1'] == feat1 and inter['feature2'] == feat2) or \
                           (inter['feature1'] == feat2 and inter['feature2'] == feat1):
                            found_score = inter['composite_score']
                            break
                    interaction_matrix[i, j] = found_score
        
        # 绘制热力图
        if len(top_features_interaction) > 1:  # 确保有足够特征
            sns.heatmap(interaction_matrix, 
                       xticklabels=top_features_interaction, 
                       yticklabels=top_features_interaction, 
                       cmap='YlOrRd', ax=ax4,
                       cbar_kws={'label': '交互强度'})
            ax4.set_title('特征交互热力图 (Top 特征)')
            plt.setp(ax4.get_xticklabels(), rotation=45, ha='right')
        else:
            ax4.text(0.5, 0.5, '特征数量不足\n无法生成热力图', 
                    ha='center', va='center', transform=ax4.transAxes)
            ax4.set_title('特征交互热力图')
        
        # 5. 聚类可视化
        if clusters:
            ax5 = fig.add_subplot(gs[2, :])
            cluster_ids = sorted(clusters.keys())
            cluster_sizes = [len(clusters[cluster_id]) for cluster_id in cluster_ids]
            cluster_means = [np.mean([f['attention_mean'] for f in clusters[cluster_id]]) 
                           for cluster_id in cluster_ids]
            
            colors = plt.cm.Set3(np.linspace(0, 1, len(clusters)))
            bars = ax5.bar(range(len(clusters)), cluster_means, color=colors, alpha=0.7)
            
            # 添加数值标签
            for i, (mean, size) in enumerate(zip(cluster_means, cluster_sizes)):
                ax5.text(i, mean + 0.001, f'size: {size}', ha='center', va='bottom', fontsize=9)
            
            ax5.set_xlabel('聚类')
            ax5.set_ylabel('平均注意力权重')
            ax5.set_title('特征聚类分析')
            ax5.set_xticks(range(len(clusters)))
            ax5.set_xticklabels([f'Cluster {i+1}' for i in range(len(clusters))])
        
        plt.tight_layout()
        
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        plt.savefig(f'comprehensive_analysis_{timestamp}.png', dpi=300, bbox_inches='tight')
        plt.show()
        
    except Exception as e:
        print(f"⚠️ 可视化失败: {e}")
        import traceback
        traceback.print_exc()

# 直接使用您提供的函数（确保这些函数在同一个文件中）
# extract_vsn_attention_final, analyze_attention_weights, save_attention_results, visualize_top_features

if __name__ == "__main__":
    extract_and_analyze_interactions()