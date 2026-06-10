import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings
import random
import os
import json
import logging
from datetime import datetime

warnings.filterwarnings('ignore')

from config import Config
from dataloader import MultimodalDataset
from multimodel import MultimodalModel
from torch.utils.data import DataLoader

NUMERIC_FEATURES = ["Cl", "IVIGDay", "LDH", "HGB1", "MPV1", "HCT1", "PLT1", "GLB", "WBC1", "Lym1",
        "K", "Ca", "DBIL", "RDW-CV1", "RBC1", "ANC1", "P", "PDW1", "ALT", "PCT1",
        "RDW-SD1", "r-GT", "AST", "ALB", "FeverDay", "Mg", "Age", "TB", "LabTestDay",
        "Cr", "CRP1", "Na", "UN", "P-LCR1", "ESR1", "IDIL"]

CATEGORICAL_FEATURES_WITH_VOCABULARY = {    
        "Sex": [0,1], "Conj": [0,1], "Lips": [0,1], "Limbs": [0,1], "Rash": [0,1], 
        "Lymph": [0,1], "DigeSys": [0,1], "NervSys": [0,1], "RespSys": [0,1],
        "MuscSys": [0,1], "ecg_is_abnormal": [0,1], "Sinus Tachycardia": [0,1], 
        "sinus arrhythmia": [0,1], "Abnormal T Waves": [0,1], "Conduction block": [0,1]}

FEATURE_NAMES = ["Sex", "Conj", "Lips", "Limbs", "Rash", "Lymph", "DigeSys", "NervSys", "RespSys",
        "MuscSys", "ecg_is_abnormal", "Sinus Tachycardia", "sinus arrhythmia",
        "Abnormal T Waves", "Conduction block", "Cl", "IVIGDay", "LDH", "HGB1", "MPV1",
        "HCT1", "PLT1", "GLB", "WBC1", "Lym1", "K", "Ca", "DBIL", "RDW-CV1", "RBC1",
        "ANC1", "P", "PDW1", "ALT", "PCT1", "RDW-SD1", "r-GT", "AST", "ALB", "FeverDay",
        "Mg", "Age", "TB", "LabTestDay", "Cr", "CRP1", "Na", "UN", "P-LCR1", "ESR1", "IDIL"]

TARGET_FEATURE_NAME = "IVIG"

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(f'analysis_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log'),
        logging.StreamHandler()
    ]
)

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def monitor_performance(func):
    def wrapper(*args, **kwargs):
        start_time = datetime.now()
        start_memory = torch.cuda.memory_allocated() if torch.cuda.is_available() else 0
        
        logging.info(f"开始执行 {func.__name__}")
        result = func(*args, **kwargs)
        
        end_time = datetime.now()
        end_memory = torch.cuda.memory_allocated() if torch.cuda.is_available() else 0
        
        execution_time = (end_time - start_time).total_seconds()
        memory_used = (end_memory - start_memory) / 1024**2  # MB
        
        logging.info(f"{func.__name__} 执行完成 - 耗时: {execution_time:.2f}秒, 内存使用: {memory_used:.2f}MB")
        
        return result
    return wrapper

def safe_model_forward(model, table_data, ecg_leads, has_image):
    try:
        with torch.no_grad():
            outputs = model(table_data, ecg_leads, has_image)
        return outputs
    except RuntimeError as e:
        if 'out of memory' in str(e):
            logging.warning("GPU内存不足，尝试清理缓存")
            torch.cuda.empty_cache()
            return None
        else:
            raise e

@monitor_performance
def diagnose_data(test_loader, max_batches=10):
    logging.info("开始数据诊断")
    
    print("=" * 50)
    print("数据诊断报告")
    print("=" * 50)
    
    total_samples = 0
    valid_ecg_samples = 0
    table_features_found = set()
    ecg_shapes = []
    
    for batch_idx, batch in enumerate(test_loader):
        if batch_idx >= max_batches:
            break
            
        try:
            has_image = batch['has_image']
            batch_total = len(has_image)
            batch_valid_ecg = has_image.sum().item()
            
            total_samples += batch_total
            valid_ecg_samples += batch_valid_ecg
            
            table_features_found.update(batch['table'].keys())
            ecg_shapes.append(batch['ecg_leads'].shape)
            
            print(f"Batch {batch_idx}: {batch_total} 样本, {batch_valid_ecg} 个有ECG图像")
            print(f"  ECG shape: {batch['ecg_leads'].shape}")
            
            if batch_valid_ecg > 0:
                valid_indices = has_image.bool().squeeze() 
                if valid_indices.dim() == 0:
                    valid_indices = valid_indices.unsqueeze(0)
                
                if valid_indices.any():
                    try:
                        ecg_valid_data = batch['ecg_leads'][valid_indices]
                        ecg_mean = ecg_valid_data.mean().item()
                        ecg_std = ecg_valid_data.std().item()
                        print(f"  有效ECG数据 - 均值: {ecg_mean:.4f}, 标准差: {ecg_std:.4f}")
                    except IndexError as e:
                        logging.warning(f"布尔索引失败，使用索引列表: {e}")
                        valid_idx_list = valid_indices.nonzero(as_tuple=True)[0]
                        if len(valid_idx_list) > 0:
                            ecg_valid_data = batch['ecg_leads'][valid_idx_list]
                            ecg_mean = ecg_valid_data.mean().item()
                            ecg_std = ecg_valid_data.std().item()
                            print(f"  有效ECG数据 - 均值: {ecg_mean:.4f}, 标准差: {ecg_std:.4f}")
                        
        except Exception as e:
            logging.warning(f"处理batch {batch_idx}时出错: {e}")
            continue
    
    print(f"\n数据质量总结:")
    print(f"- 总样本数: {total_samples}")
    print(f"- 有效ECG样本数: {valid_ecg_samples}")
    print(f"- ECG有效率: {valid_ecg_samples/max(1, total_samples)*100:.1f}%")
    print(f"- 表格特征数: {len(table_features_found)}")
    
    missing_features = set(FEATURE_NAMES) - table_features_found
    if missing_features:
        print(f"- 缺失的特征: {missing_features}")
    else:
        print(f"- 所有特征都存在")
    
    if ecg_shapes:
        unique_shapes = set(ecg_shapes)
        print(f"- ECG形状: {list(unique_shapes)}")
    
    logging.info(f"数据诊断完成: {total_samples}样本, {valid_ecg_samples}有效ECG")
    return valid_ecg_samples > 0

@monitor_performance
def analyze_table_features_robust(model, test_loader, device, num_samples=30, seed=42):
    set_seed(seed)
    logging.info("开始表格特征重要性分析")
    
    print("\n分析表格特征重要性（梯度方法）...")
    
    model.eval()
    all_gradients = []
    processed_samples = 0
    
    for batch_idx, batch in enumerate(test_loader):
        if processed_samples >= num_samples:
            break
            
        try:
            table_data = {k: v.to(device) for k, v in batch['table'].items()}
            ecg_leads = batch['ecg_leads'].to(device)
            has_image = batch['has_image'].to(device)
            
            if has_image.dim() > 1:
                has_image = has_image.squeeze()
            has_image = has_image.bool()
            
            for k, v in table_data.items():
                if v.dtype in [torch.float32, torch.float64]:
                    v.requires_grad_(True)
            
            model.zero_grad()
            for param in model.parameters():
                param.grad = None
            
            outputs = model(table_data, ecg_leads, has_image)
            
            probs = torch.softmax(outputs, dim=1)
            loss = probs[:, 1].sum() 
            
            loss.backward()
            
            batch_gradients = []
            for feature_name in FEATURE_NAMES:
                if (feature_name in table_data and 
                    table_data[feature_name].grad is not None and
                    table_data[feature_name].requires_grad):
                    grad_magnitude = table_data[feature_name].grad.abs().mean().item()
                    batch_gradients.append(grad_magnitude)
                else:
                    batch_gradients.append(0.0)
            
            all_gradients.append(batch_gradients)
            processed_samples += len(batch['ecg_leads'])
            
            if batch_idx % 5 == 0:
                logging.info(f"  已处理 {processed_samples} 个样本...")
                
        except Exception as e:
            logging.warning(f"处理batch {batch_idx}时出错: {e}")
            continue
    
    if len(all_gradients) == 0:
        logging.warning("无法获取任何梯度信息，使用均匀重要性")
        return np.ones(len(FEATURE_NAMES)) / len(FEATURE_NAMES)
    
    feature_importance = np.mean(all_gradients, axis=0)
    
    if feature_importance.max() > 0:
        feature_importance = feature_importance / feature_importance.max()
    
    logging.info(f"表格特征分析完成: {len(all_gradients)}批次")
    return feature_importance

@monitor_performance
def analyze_ecg_leads_stable(model, test_loader, device, num_samples=20, seed=42):
    set_seed(seed)
    logging.info("开始ECG导联重要性分析")
    
    print("\n分析ECG导联重要性（稳定版）...")
    
    model.eval()
    all_lead_importance = []
    processed_samples = 0
    ecg_samples_found = 0
    
    for batch_idx, batch in enumerate(test_loader):
        if processed_samples >= num_samples:
            break
            
        try:
            table_data = {k: v.to(device) for k, v in batch['table'].items()}
            ecg_leads = batch['ecg_leads'].to(device)
            has_image = batch['has_image'].to(device)
            
            if has_image.dim() > 1:
                has_image = has_image.squeeze()
            has_image = has_image.bool()
            
            valid_indices = has_image.nonzero(as_tuple=True)[0]
            if len(valid_indices) == 0:
                continue
            
            valid_table = {k: v[valid_indices] for k, v in table_data.items()}
            valid_ecg = ecg_leads[valid_indices]
            valid_has_image = has_image[valid_indices]
            
            ecg_samples_found += len(valid_indices)
            
            with torch.no_grad():
                baseline_outputs = model(valid_table, valid_ecg, valid_has_image)
                baseline_probs = torch.softmax(baseline_outputs, dim=1)[:, 1] 
                
                batch_lead_importance = np.zeros(12)
                lead_effect_count = np.zeros(12)
                
                for sample_idx in range(len(valid_ecg)):
                    sample_ecg = valid_ecg[sample_idx:sample_idx+1]
                    sample_table = {k: v[sample_idx:sample_idx+1] for k, v in valid_table.items()}
                    sample_has_image = valid_has_image[sample_idx:sample_idx+1]
                    
                    sample_baseline = baseline_probs[sample_idx].item()
                    
                    for lead_idx in range(12):
                        masked_ecg = sample_ecg.clone()
                        
                        
                        lead_mean = sample_ecg[:, lead_idx].mean()
                        masked_ecg[:, lead_idx] = lead_mean
                        
                        masked_outputs = model(sample_table, masked_ecg, sample_has_image)
                        masked_probs = torch.softmax(masked_outputs, dim=1)[:, 1].item()
                        
                        
                        importance = abs(sample_baseline - masked_probs)
                        
                        batch_lead_importance[lead_idx] += importance
                        lead_effect_count[lead_idx] += 1
                
                
                if lead_effect_count.sum() > 0:
                    avg_importance = batch_lead_importance / np.maximum(lead_effect_count, 1)
                    all_lead_importance.append(avg_importance)
                
                processed_samples += len(valid_indices)
                
                if batch_idx % 2 == 0:
                    logging.info(f"  已处理 {processed_samples} 个ECG样本")
                    
        except Exception as e:
            logging.warning(f"处理ECG batch {batch_idx}时出错: {e}")
            continue
    
    if len(all_lead_importance) == 0:
        logging.warning("无法分析任何ECG导联数据")
        return np.zeros(12)
    
    
    lead_importance = np.mean(all_lead_importance, axis=0)
    
    
    if lead_importance.max() > 0:
        lead_importance = lead_importance / lead_importance.max()
    
    logging.info(f"ECG导联分析完成: {len(all_lead_importance)}批次, {ecg_samples_found}样本")
    return lead_importance

@monitor_performance
def analyze_cross_modal_stable(model, test_loader, device, num_samples=15, seed=42):
    """稳定的跨模态分析"""
    set_seed(seed)
    logging.info("开始跨模态分析")
    
    print("\n分析跨模态融合（稳定版）...")
    
    model.eval()
    table_importance = []
    ecg_importance = []
    fusion_scores = []
    
    for batch_idx, batch in enumerate(test_loader):
        if len(table_importance) >= num_samples:
            break
            
        try:
            table_data = {k: v.to(device) for k, v in batch['table'].items()}
            ecg_leads = batch['ecg_leads'].to(device)
            has_image = batch['has_image'].to(device)
            
           
            if has_image.dim() > 1:
                has_image = has_image.squeeze()
            has_image = has_image.bool()
            
           
            valid_indices = has_image.nonzero(as_tuple=True)[0]
            if len(valid_indices) == 0:
                continue
                
            valid_table = {k: v[valid_indices] for k, v in table_data.items()}
            valid_ecg = ecg_leads[valid_indices]
            valid_has_image = has_image[valid_indices]
            
            with torch.no_grad():
               
                full_outputs = model(valid_table, valid_ecg, valid_has_image)
                full_probs = torch.softmax(full_outputs, dim=1)[:, 1]
                
            
                zero_ecg = torch.zeros_like(valid_ecg)
                table_only_outputs = model(valid_table, zero_ecg, valid_has_image)
                table_only_probs = torch.softmax(table_only_outputs, dim=1)[:, 1]
                
                baseline_table = {}
                for k, v in valid_table.items():
                    if k in NUMERIC_FEATURES:
                        baseline_table[k] = torch.zeros_like(v)
                    else:
                        baseline_table[k] = torch.zeros_like(v)
                
                ecg_only_outputs = model(baseline_table, valid_ecg, valid_has_image)
                ecg_only_probs = torch.softmax(ecg_only_outputs, dim=1)[:, 1]
                
                
                table_contribution = abs(full_probs - ecg_only_probs).mean().item()
                ecg_contribution = abs(full_probs - table_only_probs).mean().item()
                
                
                additive_probs = (table_only_probs + ecg_only_probs) / 2
                fusion_effect = abs(full_probs - additive_probs).mean().item()
                
                table_importance.append(table_contribution)
                ecg_importance.append(ecg_contribution)
                fusion_scores.append(fusion_effect)
                
                if batch_idx % 2 == 0:
                    logging.info(f"  已分析 {len(table_importance)} 个批次")
                    
        except Exception as e:
            logging.warning(f"处理跨模态batch {batch_idx}时出错: {e}")
            continue
    
    if len(table_importance) == 0:
        logging.warning("无法获取有效的跨模态信息")
        return np.array([]), np.array([]), np.array([])
    
    logging.info(f"跨模态分析完成: {len(table_importance)}有效样本")
    return np.array(table_importance), np.array(ecg_importance), np.array(fusion_scores)

@monitor_performance
def analyze_feature_interaction(model, test_loader, device, num_samples=10, seed=42):
    """分析特征交互作用"""
    set_seed(seed)
    logging.info("开始特征交互分析")
    
    print("\n分析特征交互作用...")
    
    model.eval()
    interaction_scores = {}
    
   
    important_features = ['CRP1', 'Age', 'PLT1', 'ESR1', 'LDH', 'IVIGDay']
    
    for feature_name in important_features:
        if feature_name not in FEATURE_NAMES:
            continue
            
        interaction_scores[feature_name] = []
        
        for batch_idx, batch in enumerate(test_loader):
            if len(interaction_scores[feature_name]) >= num_samples:
                break
                
            try:
                table_data = {k: v.to(device) for k, v in batch['table'].items()}
                ecg_leads = batch['ecg_leads'].to(device)
                has_image = batch['has_image'].to(device)
                
                
                if has_image.dim() > 1:
                    has_image = has_image.squeeze()
                has_image = has_image.bool()
                
                valid_indices = has_image.nonzero(as_tuple=True)[0]
                if len(valid_indices) == 0:
                    continue
                
                valid_table = {k: v[valid_indices] for k, v in table_data.items()}
                valid_ecg = ecg_leads[valid_indices]
                valid_has_image = has_image[valid_indices]
                
                with torch.no_grad():
                    
                    normal_outputs = model(valid_table, valid_ecg, valid_has_image)
                    normal_probs = torch.softmax(normal_outputs, dim=1)[:, 1]
                    
                   
                    perturbed_table = valid_table.copy()
                    if feature_name in perturbed_table:
                        
                        perturbation = torch.randn_like(perturbed_table[feature_name]) * 0.1
                        perturbed_table[feature_name] = perturbed_table[feature_name] + perturbation
                    
                    perturbed_outputs = model(perturbed_table, valid_ecg, valid_has_image)
                    perturbed_probs = torch.softmax(perturbed_outputs, dim=1)[:, 1]
                    
                   
                    interaction = abs(normal_probs - perturbed_probs).mean().item()
                    interaction_scores[feature_name].append(interaction)
                    
            except Exception as e:
                logging.warning(f"处理特征{feature_name}时出错: {e}")
                continue
    
    logging.info("特征交互分析完成")
    return interaction_scores

def statistical_significance_test(feature_importance, n_permutations=1000, seed=42):
    
    set_seed(seed)
    logging.info("开始显著性检验")
    
    print("\n进行特征重要性显著性检验...")
    
    original_importance = feature_importance.copy()
    null_distribution = []
    
    for i in range(n_permutations):
        shuffled = np.random.permutation(feature_importance)
        null_distribution.append(shuffled)
    
    null_distribution = np.array(null_distribution)
    p_values = np.mean(null_distribution >= original_importance, axis=0)
    
    significant_features = []
    for i, (feature, p_val) in enumerate(zip(FEATURE_NAMES, p_values)):
        if p_val < 0.05:
            significant_features.append({
                'feature': feature,
                'p_value': p_val,
                'importance': original_importance[i],
                'significant': p_val < 0.01  # 非常显著
            })
    
    logging.info(f"显著性检验完成: {len(significant_features)}个显著特征")
    return significant_features

def save_analysis_results(feature_importance, lead_importance, table_imp, ecg_imp, 
                         fusion_scores, interaction_scores, significant_features, output_dir):
    
    os.makedirs(output_dir, exist_ok=True)
    
    results = {
        'timestamp': datetime.now().isoformat(),
        'feature_importance': {
            'names': FEATURE_NAMES,
            'scores': feature_importance.tolist(),
            'significant_features': significant_features
        },
        'lead_importance': {
            'names': ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6'],
            'scores': lead_importance.tolist()
        },
        'cross_modal_analysis': {
            'table_importance': table_imp.tolist() if len(table_imp) > 0 else [],
            'ecg_importance': ecg_imp.tolist() if len(ecg_imp) > 0 else [],
            'fusion_scores': fusion_scores.tolist() if len(fusion_scores) > 0 else []
        },
        'feature_interaction': interaction_scores,
        'statistics': {
            'table_importance_mean': float(np.mean(table_imp)) if len(table_imp) > 0 else 0,
            'ecg_importance_mean': float(np.mean(ecg_imp)) if len(ecg_imp) > 0 else 0,
            'fusion_effect_mean': float(np.mean(fusion_scores)) if len(fusion_scores) > 0 else 0
        }
    }
    
   
    with open(os.path.join(output_dir, 'analysis_results.json'), 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    
    feature_df = pd.DataFrame({
        'feature': FEATURE_NAMES,
        'importance': feature_importance,
        'type': ['数值特征' if name in NUMERIC_FEATURES else '分类特征' for name in FEATURE_NAMES]
    }).sort_values('importance', ascending=False)
    
    feature_df.to_csv(os.path.join(output_dir, 'feature_importance.csv'), index=False, encoding='utf-8-sig')
    
    logging.info(f"分析结果已保存到: {output_dir}")

@monitor_performance
def visualize_enhanced_results(feature_importance, lead_importance, table_imp, ecg_imp, 
                             fusion_scores, interaction_scores, significant_features, output_dir):
    """增强的可视化"""
    logging.info("开始结果可视化")
    
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    
    os.makedirs(output_dir, exist_ok=True)
    
    
    fig = plt.figure(figsize=(20, 16))
    
    
    ax1 = plt.subplot(2, 3, 1)
    top_indices = np.argsort(feature_importance)[-15:][::-1]
    top_features = [FEATURE_NAMES[i] for i in top_indices]
    top_importance = feature_importance[top_indices]
    
   
    sig_features_set = {sf['feature'] for sf in significant_features}
    colors = ['red' if feat in sig_features_set else 'skyblue' for feat in top_features]
    
    bars = ax1.barh(range(len(top_features)), top_importance, color=colors, alpha=0.7)
    ax1.set_yticks(range(len(top_features)))
    ax1.set_yticklabels(top_features)
    ax1.set_xlabel('重要性得分')
    ax1.set_title('Top 15 表格特征重要性\n(红色表示统计显著)')
    ax1.grid(axis='x', alpha=0.3)
    
   
    ax2 = plt.subplot(2, 3, 2)
    lead_names = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']
    
    if np.any(lead_importance > 0):
        colors = plt.cm.viridis(lead_importance / max(lead_importance))
        bars = ax2.bar(lead_names, lead_importance, color=colors, alpha=0.7)
        ax2.set_ylabel('重要性得分')
        ax2.set_title('ECG导联重要性')
        plt.sca(ax2)
        plt.xticks(rotation=45)
        ax2.grid(axis='y', alpha=0.3)
    
   
    ax3 = plt.subplot(2, 3, 3)
    if len(table_imp) > 0 and len(ecg_imp) > 0:
        modalities = ['表格特征', 'ECG图像', '融合效应']
        values = [np.mean(table_imp), np.mean(ecg_imp), np.mean(fusion_scores)]
        errors = [np.std(table_imp), np.std(ecg_imp), np.std(fusion_scores)]
        
        bars = ax3.bar(modalities, values, yerr=errors, capsize=5, alpha=0.7,
                      color=['#FF6B6B', '#4ECDC4', '#9B59B6'])
        ax3.set_ylabel('贡献度')
        ax3.set_title('跨模态贡献对比')
        ax3.grid(axis='y', alpha=0.3)
    
   
    ax4 = plt.subplot(2, 3, 4)
    if len(fusion_scores) > 0:
        ax4.hist(fusion_scores, bins=15, alpha=0.7, color='purple', edgecolor='black')
        ax4.axvline(np.mean(fusion_scores), color='red', linestyle='--', 
                   label=f'均值: {np.mean(fusion_scores):.3f}')
        ax4.set_xlabel('融合效应得分')
        ax4.set_ylabel('频数')
        ax4.set_title('融合效应分布')
        ax4.legend()
        ax4.grid(alpha=0.3)
    
    
    ax5 = plt.subplot(2, 3, 5)
    if len(table_imp) > 0 and len(ecg_imp) > 0:
        correlation = np.corrcoef(table_imp, ecg_imp)[0, 1]
        ax5.scatter(table_imp, ecg_imp, alpha=0.6, s=50, color='#9B59B6')
        ax5.set_xlabel('表格特征重要性')
        ax5.set_ylabel('ECG重要性')
        ax5.set_title(f'模态相关性 (r={correlation:.3f})')
        
       
        if len(table_imp) > 1:
            z = np.polyfit(table_imp, ecg_imp, 1)
            p = np.poly1d(z)
            ax5.plot(table_imp, p(table_imp), "r--", alpha=0.8)
        ax5.grid(alpha=0.3)
    
   
    ax6 = plt.subplot(2, 3, 6)
    if interaction_scores:
        features = list(interaction_scores.keys())
        scores = [np.mean(interaction_scores[f]) for f in features]
        
        bars = ax6.barh(features, scores, color='lightgreen', alpha=0.7)
        ax6.set_xlabel('交互作用得分')
        ax6.set_title('特征-ECG交互作用')
        ax6.grid(axis='x', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'enhanced_analysis.png'), dpi=300, bbox_inches='tight')
    plt.show()
    
    logging.info("可视化完成")
    return correlation if 'correlation' in locals() else 0.0

def print_analysis_summary(feature_importance, lead_importance, table_imp, ecg_imp, 
                          fusion_scores, significant_features, correlation):
    
    print("\n" + "="*60)
    print("分析结果摘要")
    print("="*60)
  
    top_features_idx = np.argsort(feature_importance)[-10:][::-1]
    print("\nTop 10 重要表格特征:")
    for i, idx in enumerate(top_features_idx, 1):
        feature_name = FEATURE_NAMES[idx]
        importance = feature_importance[idx]
        sig_flag = "***" if any(sf['feature'] == feature_name and sf['significant'] for sf in significant_features) else ""
        print(f"{i:2d}. {feature_name:20s}: {importance:.6f} {sig_flag}")
    
   
    if significant_features:
        print(f"\n统计显著特征 (p < 0.01):")
        for i, sf in enumerate([s for s in significant_features if s['significant']], 1):
            print(f"{i:2d}. {sf['feature']:20s}: p={sf['p_value']:.4f}")
    
   
    if np.any(lead_importance > 0):
        lead_names = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']
        top_leads_idx = np.argsort(lead_importance)[-5:][::-1]
        print("\nTop 5 重要ECG导联:")
        for i, idx in enumerate(top_leads_idx, 1):
            lead_name = lead_names[idx]
            importance = lead_importance[idx]
            print(f"{i:2d}. {lead_name}导联: {importance:.6f}")
    
    
    if len(table_imp) > 0 and len(ecg_imp) > 0:
        print(f"\n跨模态融合分析:")
        print(f"表格特征平均重要性: {np.mean(table_imp):.6f} ± {np.std(table_imp):.6f}")
        print(f"ECG图像平均重要性: {np.mean(ecg_imp):.6f} ± {np.std(ecg_imp):.6f}")
        print(f"融合效应平均得分: {np.mean(fusion_scores):.6f} ± {np.std(fusion_scores):.6f}")
        print(f"双模态相关性: {correlation:.4f}")
    
    
    print(f"\n稳定性报告:")
    print(f"表格特征重要性标准差: {np.std(feature_importance):.6f}")
    if np.any(lead_importance > 0):
        print(f"ECG导联重要性标准差: {np.std(lead_importance):.6f}")
    if len(table_imp) > 0:
        print(f"表格模态重要性标准差: {np.std(table_imp):.6f}")
        print(f"ECG模态重要性标准差: {np.std(ecg_imp):.6f}")

def main_enhanced():
    set_seed(42)  
    
    try:
      
        output_dir = f"analysis_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        os.makedirs(output_dir, exist_ok=True)
        
        print("加载数据和模型...")
        logging.info("开始多模态可解释性分析")
        
      
        train_df = pd.read_csv(Config.train_table_path)
        test_df = pd.read_csv(Config.test_table_path)
        
        def collate_fn(batch):
            tables = {k: torch.stack([item['table'][k] for item in batch]) 
                     for k in batch[0]['table'].keys()}
            ecg_leads = torch.stack([item['ecg_leads'] for item in batch])
            labels = torch.stack([item['label'] for item in batch])
            has_image = torch.stack([item['has_image'] for item in batch])
            return {
                'table': tables, 
                'ecg_leads': ecg_leads, 
                'label': labels, 
                'has_image': has_image
            }
        
       
        test_dataset = MultimodalDataset(test_df, Config.test_image_dir, is_train=False)
        test_loader = DataLoader(test_dataset, batch_size=Config.batch_size, 
                                collate_fn=collate_fn, shuffle=False)
        
      
        model = MultimodalModel().to(Config.device)
        model.load_state_dict(torch.load('best_swin_model.pth', map_location=Config.device))
        model.eval()
        print("模型加载成功!")
        
       
        has_valid_ecg = diagnose_data(test_loader)
        
        if not has_valid_ecg:
            print("警告: 数据中没有有效的ECG图像，某些分析可能无法进行")
        
      
        feature_importance = analyze_table_features_robust(model, test_loader, Config.device)
        lead_importance = analyze_ecg_leads_stable(model, test_loader, Config.device)
        table_imp, ecg_imp, fusion_scores = analyze_cross_modal_stable(model, test_loader, Config.device)
        interaction_scores = analyze_feature_interaction(model, test_loader, Config.device)
        
      
        significant_features = statistical_significance_test(feature_importance)
        
       
        correlation = visualize_enhanced_results(
            feature_importance, lead_importance, table_imp, ecg_imp, 
            fusion_scores, interaction_scores, significant_features, output_dir
        )
        
  
        save_analysis_results(
            feature_importance, lead_importance, table_imp, ecg_imp,
            fusion_scores, interaction_scores, significant_features, output_dir
        )
        
  
        print_analysis_summary(
            feature_importance, lead_importance, table_imp, ecg_imp,
            fusion_scores, significant_features, correlation
        )
        
        print(f"\n分析完成！结果已保存到: {output_dir}")
        logging.info("多模态可解释性分析完成")
        
    except Exception as e:
        error_msg = f"分析过程中出现错误: {e}"
        print(error_msg)
        logging.error(error_msg, exc_info=True)
        import traceback
        traceback.print_exc()
    
    finally:
        if 'model' in locals():
            del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

if __name__ == "__main__":
    main_enhanced()