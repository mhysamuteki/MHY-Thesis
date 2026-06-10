import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import LabelEncoder
import xgboost as xgb
import warnings
import os
from datetime import datetime
warnings.filterwarnings('ignore')

def evaluate_synthetic_data_xgb(real_data, synthetic_data, model_name, test_size=0.3):
    """
    使用XGBoost评估合成数据质量的函数
    
    参数:
    real_data -- 原始真实数据 (DataFrame)
    synthetic_data -- 合成数据 (DataFrame)
    model_name -- 生成模型的名称 (字符串)
    test_size -- 测试集比例
    """
    
    # 1. 创建标签
    real_data = real_data.copy()
    synthetic_data = synthetic_data.copy()
    
    real_data['is_real'] = 1
    synthetic_data['is_real'] = 0
    
    # 2. 合并并打乱数据
    combined_data = pd.concat([real_data, synthetic_data], ignore_index=True, axis=0)
    combined_data = combined_data.sample(frac=1, random_state=42).reset_index(drop=True)
    
    # 3. 准备特征和目标
    X = combined_data.drop('is_real', axis=1)
    y = combined_data['is_real']
    
    # 4. 处理分类变量（如果存在）
    categorical_columns = X.select_dtypes(include=['object', 'category']).columns
    if len(categorical_columns) > 0:
        print(f"  检测到分类变量: {list(categorical_columns)}，正在进行标签编码...")
        le = LabelEncoder()
        for col in categorical_columns:
            # 合并处理以确保编码一致性
            combined_values = pd.concat([real_data[col], synthetic_data[col]], axis=0)
            le.fit(combined_values)
            X[col] = le.transform(X[col])
    
    # 5. 划分训练集和测试集
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=42
    )
    
    # 6. 训练XGBoost分类器
    model = xgb.XGBClassifier(
        random_state=42,
        eval_metric='logloss',
        use_label_encoder=False,
        max_depth=6,
        learning_rate=0.1,
        n_estimators=100
    )
    
    model.fit(X_train, y_train)
    
    # 7. 预测并计算AUC
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    auc_score = roc_auc_score(y_test, y_pred_proba)
    
    print(f"{model_name} 合成数据的评估结果:")
    print(f"  ROC AUC: {auc_score:.4f}")
    print(f"  不可区分度: {2 * (0.5 - abs(0.5 - auc_score)):.4f}")  # 越接近1越好
    print("-" * 50)
    
    return auc_score

def cross_validate_synthetic_data(real_data, synthetic_data, model_name, n_runs=5):
    """
    进行交叉验证以获得更稳定的结果
    
    参数:
    real_data -- 原始真实数据
    synthetic_data -- 合成数据
    model_name -- 模型名称
    n_runs -- 运行次数
    """
    auc_scores = []
    
    for i in range(n_runs):
        # 每次使用不同的随机种子
        random_seed = 42 + i
        real_data_copy = real_data.copy()
        synthetic_data_copy = synthetic_data.copy()
        
        # 1. 创建标签
        real_data_copy['is_real'] = 1
        synthetic_data_copy['is_real'] = 0
        
        # 2. 合并并打乱数据
        combined_data = pd.concat([real_data_copy, synthetic_data_copy], ignore_index=True, axis=0)
        combined_data = combined_data.sample(frac=1, random_state=random_seed).reset_index(drop=True)
        
        # 3. 准备特征和目标
        X = combined_data.drop('is_real', axis=1)
        y = combined_data['is_real']
        
        # 4. 处理分类变量（如果存在）
        categorical_columns = X.select_dtypes(include=['object', 'category']).columns
        if len(categorical_columns) > 0:
            le = LabelEncoder()
            for col in categorical_columns:
                combined_values = pd.concat([real_data_copy[col], synthetic_data_copy[col]], axis=0)
                le.fit(combined_values)
                X[col] = le.transform(X[col])
        
        # 5. 划分训练集和测试集
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, stratify=y, random_state=random_seed
        )
        
        # 6. 训练XGBoost分类器
        model = xgb.XGBClassifier(
            random_state=random_seed,
            eval_metric='logloss',
            use_label_encoder=False,
            max_depth=6,
            learning_rate=0.1,
            n_estimators=100
        )
        
        model.fit(X_train, y_train)
        
        # 7. 预测并计算AUC
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        auc_score = roc_auc_score(y_test, y_pred_proba)
        auc_scores.append(auc_score)
        
        print(f"  {model_name} - 第 {i+1} 次运行 AUC: {auc_score:.4f}")
    
    mean_auc = np.mean(auc_scores)
    std_auc = np.std(auc_scores)
    
    print(f"{model_name} 交叉验证结果 ({n_runs}次运行):")
    print(f"  平均 AUC: {mean_auc:.4f} (±{std_auc:.4f})")
    print("=" * 50)
    
    return mean_auc, std_auc, auc_scores

def save_results_to_csv(results, std_results, all_auc_scores, filename=None):
    """
    将评估结果保存到CSV文件
    
    参数:
    results -- 平均AUC结果字典
    std_results -- 标准差结果字典
    all_auc_scores -- 所有运行的AUC分数字典
    filename -- 输出文件名
    """
    if filename is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"synthetic_data_evaluation_results_{timestamp}.csv"
    
    # 创建结果DataFrame
    result_data = []
    
    for model in results.keys():
        mean_auc = results[model]
        std_auc = std_results[model]
        individual_aucs = all_auc_scores[model]
        
        # 质量评估
        if mean_auc < 0.55:
            quality = "优秀"
            quality_score = 5
        elif mean_auc < 0.60:
            quality = "很好"
            quality_score = 4
        elif mean_auc < 0.65:
            quality = "良好"
            quality_score = 3
        elif mean_auc < 0.70:
            quality = "一般"
            quality_score = 2
        else:
            quality = "较差"
            quality_score = 1
        
        # 计算不可区分度
        indistinguishability = 2 * (0.5 - abs(0.5 - mean_auc))
        
        # 添加主要结果
        row = {
            '模型名称': model,
            '平均AUC': round(mean_auc, 4),
            'AUC标准差': round(std_auc, 4),
            '数据质量': quality,
            '质量评分': quality_score,
            '不可区分度': round(indistinguishability, 4),
            '排名': sorted(results.values()).index(mean_auc) + 1
        }
        
        # 添加每次运行的详细结果
        for i, auc in enumerate(individual_aucs, 1):
            row[f'运行{i}_AUC'] = round(auc, 4)
        
        result_data.append(row)
    
    # 创建DataFrame并排序
    df_results = pd.DataFrame(result_data)
    df_results = df_results.sort_values('平均AUC')
    
    # 重置排名
    df_results['排名'] = range(1, len(df_results) + 1)
    
    # 保存到CSV
    df_results.to_csv(filename, index=False, encoding='utf-8-sig')
    
    print(f"\n评估结果已保存到: {filename}")
    
    return df_results, filename

def create_summary_report(df_results, filename=None):
    """
    创建总结报告
    
    参数:
    df_results -- 结果DataFrame
    filename -- 输出文件名
    """
    if filename is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"evaluation_summary_{timestamp}.txt"
    
    with open(filename, 'w', encoding='utf-8') as f:
        f.write("合成数据质量评估总结报告\n")
        f.write("=" * 50 + "\n")
        f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"评估模型数量: {len(df_results)}\n\n")
        
        f.write("详细结果:\n")
        f.write("-" * 50 + "\n")
        
        for _, row in df_results.iterrows():
            f.write(f"模型: {row['模型名称']}\n")
            f.write(f"  平均AUC: {row['平均AUC']:.4f} (±{row['AUC标准差']:.4f})\n")
            f.write(f"  数据质量: {row['数据质量']}\n")
            f.write(f"  不可区分度: {row['不可区分度']:.4f}\n")
            f.write(f"  排名: #{row['排名']}\n\n")
        
        # 最佳和最差模型
        best_model = df_results.iloc[0]
        worst_model = df_results.iloc[-1]
        
        f.write("关键结论:\n")
        f.write("-" * 50 + "\n")
        f.write(f"最佳生成模型: {best_model['模型名称']} (AUC: {best_model['平均AUC']:.4f})\n")
        f.write(f"说明: 该模型生成的合成数据与真实数据最接近，分类器最难区分\n\n")
        
        f.write(f"最差生成模型: {worst_model['模型名称']} (AUC: {worst_model['平均AUC']:.4f})\n")
        f.write(f"说明: 该模型生成的合成数据与真实数据差异较大，分类器容易区分\n\n")
        
        f.write("评估标准:\n")
        f.write("-" * 50 + "\n")
        f.write("AUC < 0.55: 优秀 - 生成数据与真实数据几乎无法区分\n")
        f.write("0.55 ≤ AUC < 0.60: 很好 - 生成数据质量很高\n")
        f.write("0.60 ≤ AUC < 0.65: 良好 - 生成数据质量较好\n")
        f.write("0.65 ≤ AUC < 0.70: 一般 - 生成数据质量一般\n")
        f.write("AUC ≥ 0.70: 较差 - 生成数据与真实数据差异明显\n")
    
    print(f"总结报告已保存到: {filename}")

# 主评估流程
if __name__ == "__main__":
    # 假设你的数据已经加载完毕
    df_real = pd.read_csv('data/muti_train.csv')
    df_wgan =pd.read_csv('data/generated_combined_data.csv')
    df_ctab = pd.read_csv('data/IVIG_fake_0.csv')
    df_diff = pd.read_csv('data/diffusion_generated_combined_data.csv')
    df_gpt2 = pd.read_csv('data/multi_syn_middle_padding.csv')
    
    print("开始使用 XGBoost 评估四个生成模型的数据质量...\n")
    print("=" * 60)
    
    results = {}
    std_results = {}
    all_auc_scores = {}
    
    # 评估 WGAN-GP
    print("正在评估 WGAN-GP...")
    auc_wgan, std_wgan, aucs_wgan = cross_validate_synthetic_data(df_real, df_wgan, "WGAN-GP", n_runs=3)
    results['WGAN-GP'] = auc_wgan
    std_results['WGAN-GP'] = std_wgan
    all_auc_scores['WGAN-GP'] = aucs_wgan
    
    # 评估 CTAB-GAN
    print("正在评估 CTAB-GAN...")
    auc_ctab, std_ctab, aucs_ctab = cross_validate_synthetic_data(df_real, df_ctab, "CTAB-GAN", n_runs=3)
    results['CTAB-GAN'] = auc_ctab
    std_results['CTAB-GAN'] = std_ctab
    all_auc_scores['CTAB-GAN'] = aucs_ctab
    
    # 评估 Diffusion
    print("正在评估 Diffusion...")
    auc_diff, std_diff, aucs_diff = cross_validate_synthetic_data(df_real, df_diff, "Diffusion", n_runs=3)
    results['Diffusion'] = auc_diff
    std_results['Diffusion'] = std_diff
    all_auc_scores['Diffusion'] = aucs_diff
    
    # 评估 Distil-GPT2
    print("正在评估 Distil-GPT2...")
    auc_gpt2, std_gpt2, aucs_gpt2 = cross_validate_synthetic_data(df_real, df_gpt2, "Distil-GPT2", n_runs=3)
    results['Distil-GPT2'] = auc_gpt2
    std_results['Distil-GPT2'] = std_gpt2
    all_auc_scores['Distil-GPT2'] = aucs_gpt2
    
    # 保存结果到CSV
    df_results, csv_filename = save_results_to_csv(results, std_results, all_auc_scores)
    
    # 创建总结报告
    create_summary_report(df_results)
    
    # 控制台输出总结
    print("\n" + "=" * 80)
    print("最终评估结果总结 (XGBoost 分类器)")
    print("=" * 80)
    
    print(f"{'模型':<15} | {'平均AUC':<10} | {'标准差':<8} | {'数据质量':<10} | {'排名'}")
    print("-" * 70)
    
    for _, row in df_results.iterrows():
        print(f"{row['模型名称']:<15} | {row['平均AUC']:.4f}     | ±{row['AUC标准差']:.4f}  | {row['数据质量']:<10} | #{row['排名']}")
    
    # 可视化结果（可选）
    try:
        import matplotlib.pyplot as plt
        
        models = df_results['模型名称'].tolist()
        aucs = df_results['平均AUC'].tolist()
        errors = df_results['AUC标准差'].tolist()
        
        plt.figure(figsize=(12, 7))
        bars = plt.bar(models, aucs, yerr=errors, capsize=8, alpha=0.7, 
                      color=['#ff9999', '#66b3ff', '#99ff99', '#ffcc99'])
        
        # 添加基准线
        plt.axhline(y=0.5, color='red', linestyle='--', alpha=0.7, label='理想值 (AUC=0.5)')
        plt.axhline(y=0.6, color='orange', linestyle='--', alpha=0.5, label='良好阈值 (AUC=0.6)')
        
        plt.ylabel('ROC AUC Score')
        plt.title('生成模型数据质量评估 (XGBoost分类器)\nAUC越低表示生成数据质量越高')
        plt.legend()
        plt.grid(axis='y', alpha=0.3)
        
        # 在柱子上添加数值标签
        for bar, auc in zip(bars, aucs):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                    f'{auc:.3f}', ha='center', va='bottom', fontweight='bold')
        
        plt.tight_layout()
        
        # 保存图表
        plot_filename = f"evaluation_plot_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
        plt.savefig(plot_filename, dpi=300, bbox_inches='tight')
        print(f"\n可视化图表已保存到: {plot_filename}")
        plt.show()
        
    except ImportError:
        print("\n注意: 未安装matplotlib，跳过可视化。如需绘图请安装: pip install matplotlib")