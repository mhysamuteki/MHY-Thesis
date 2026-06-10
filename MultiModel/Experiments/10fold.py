import torch
from torch.utils.data import Dataset
from torchvision import transforms
from timm.models.swin_transformer import SwinTransformer
from PIL import Image
import torch.nn as nn
import os
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, roc_auc_score, accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold
import matplotlib.pyplot as plt
import json
import time

from multimodel import MultimodalModel
from dataloader import MultimodalDataset

class Config:
    # 数据参数
    table_dim = 51
    num_classes = 2  # 二分类任务
    
    # 路径配置
    train_image_dir = 'G:/projects/muti-model/train'
    test_image_dir = 'G:/projects/muti-model/test'
    train_table_path = 'G:/projects/muti-model/output_csv/muti_train_img.csv'  
    test_table_path = 'G:/projects/muti-model/output_csv/muti_test_img.csv'
    
    # 导联特定尺寸配置
    lead_sizes = {
        'I': (1510, 214),
        'II': (1486, 232),
        'III': (1482, 236),
        'V1': (1518, 202),
        'V2': (1522, 232),
        'V3': (1516, 214),
        'V4': (1520, 270),
        'V5': (1520, 234),
        'V6': (1522, 232),
        'aVF': (1488, 230),
        'aVR': (1482, 234),
        'aVL': (1490, 250)
    }
    
    # 统一的目标尺寸
    target_height = 224
    target_width = 224
    
    # Swin Transformer参数
    swin_embed_dim = 128
    swin_depths = [2, 2, 6, 2]
    swin_num_heads = [4, 8, 16, 32]
    swin_window_size = 7
    swin_drop_rate = 0.1
    
    # 模型参数
    dim = 256  # 统一特征维度
    table_depth = 4  # 表格Transformer层数
    fusion_depth = 2  # 融合层数
    heads = 8  # 注意力头数
    dropout = 0.1
    
    # ECG Transformer参数
    ecg_num_heads = 8      # 注意力头数
    ecg_hidden_dim = 512   # Transformer隐藏层维度
    ecg_transformer_layers = 4  # Transformer层数
    
    # 训练参数
    batch_size = 4  # Swin需要更小的batch size
    epochs = 100
    lr = 5e-5  # Swin需要更小的学习率
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 交叉验证参数
    n_splits = 10  # 10折交叉验证
    random_state = 42  # 随机种子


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

# 保留原有的 MultimodalDataset 类和其他所有类定义...
# [这里保留你原有的所有类定义：MultimodalDataset, GatedLinearUnit, GatedResidualNetwork, 
# VariableSelection, LeadSwinEncoder, LeadTransformer, CrossAttention, MultimodalModel]

def calculate_metrics(y_true, y_pred_prob):
    auc = roc_auc_score(y_true, y_pred_prob)
    fpr, tpr, thresholds = roc_curve(y_true, y_pred_prob)
    optimal_idx = np.argmax(tpr - fpr)
    optimal_threshold = thresholds[optimal_idx]
    
    y_pred = (y_pred_prob >= optimal_threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    
    accuracy = accuracy_score(y_true, y_pred)
    sensitivity = tp / (tp + fn)
    specificity = tn / (tn + fp)
    
    return {
        'optimal_threshold': optimal_threshold,
        'auc': auc,
        'accuracy': accuracy,
        'sensitivity': sensitivity,
        'specificity': specificity
    }

def train_single_fold(model, train_loader, val_loader, fold, fold_results):
    """训练单个折的模型"""
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=Config.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=Config.epochs, eta_min=1e-6)
    
    scaler = torch.cuda.amp.GradScaler()
    best_val_auc = 0
    fold_history = {
        'train_loss': [],
        'train_auc': [],
        'val_auc': [],
        'val_accuracy': [],
        'val_sensitivity': [],
        'val_specificity': []
    }
    
    print(f"\n{'='*50}")
    print(f"Training Fold {fold + 1}/{Config.n_splits}")
    print(f"{'='*50}")
    
    for epoch in range(Config.epochs):
        # 训练阶段
        model.train()
        train_preds, train_labels, train_losses = [], [], []
        
        for batch_idx, batch in enumerate(train_loader):
            table_data = {k: v.to(Config.device) for k, v in batch['table'].items()}
            ecg_leads = batch['ecg_leads'].to(Config.device)
            labels = batch['label'].to(Config.device).squeeze()
            has_image = batch['has_image'].to(Config.device).bool()
            
            with torch.cuda.amp.autocast():
                outputs = model(table_data, ecg_leads, has_image)
                loss = criterion(outputs, labels)
            
            scaler.scale(loss).backward()
            
            if (batch_idx + 1) % 2 == 0:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
            
            train_preds.append(torch.softmax(outputs, dim=1).detach().cpu())
            train_labels.append(labels.detach().cpu())
            train_losses.append(loss.item())
        
        scheduler.step()
        
        # 计算训练集指标
        train_y_true = torch.cat(train_labels).numpy()
        train_y_pred_prob = torch.cat(train_preds).numpy()[:, 1]
        train_metrics = calculate_metrics(train_y_true, train_y_pred_prob)
        
        # 验证阶段
        model.eval()
        val_preds, val_labels = [], []
        with torch.no_grad():
            for batch in val_loader:
                table_data = {k: v.to(Config.device) for k, v in batch['table'].items()}
                ecg_leads = batch['ecg_leads'].to(Config.device)
                labels = batch['label'].to(Config.device).squeeze()
                has_image = batch['has_image'].to(Config.device).bool()
                
                outputs = model(table_data, ecg_leads, has_image)
                val_preds.append(torch.softmax(outputs, dim=1).cpu())
                val_labels.append(labels.cpu())
        
        val_y_true = torch.cat(val_labels).numpy()
        val_y_pred_prob = torch.cat(val_preds).numpy()[:, 1]
        val_metrics = calculate_metrics(val_y_true, val_y_pred_prob)
        
        # 记录历史
        fold_history['train_loss'].append(np.mean(train_losses))
        fold_history['train_auc'].append(train_metrics['auc'])
        fold_history['val_auc'].append(val_metrics['auc'])
        fold_history['val_accuracy'].append(val_metrics['accuracy'])
        fold_history['val_sensitivity'].append(val_metrics['sensitivity'])
        fold_history['val_specificity'].append(val_metrics['specificity'])
        
        if (epoch + 1) % 10 == 0:
            print(f"Fold {fold+1} Epoch {epoch+1}/{Config.epochs}")
            print(f"Train - Loss: {np.mean(train_losses):.4f}, AUC: {train_metrics['auc']:.4f}")
            print(f"Val   - AUC: {val_metrics['auc']:.4f}, Acc: {val_metrics['accuracy']:.4f}")
        
        # 保存最佳模型
        if val_metrics['auc'] > best_val_auc:
            best_val_auc = val_metrics['auc']
            torch.save(model.state_dict(), f'best_model_fold_{fold+1}.pth')
    
    # 记录该折的最佳结果
    fold_results[fold] = {
        'best_val_auc': best_val_auc,
        'history': fold_history,
        'final_val_metrics': val_metrics
    }
    
    return best_val_auc

def cross_validation():
    """执行10折交叉验证"""
    # 加载数据
    train_df = pd.read_csv(Config.train_table_path)
    
    # 准备数据
    full_dataset = MultimodalDataset(train_df, Config.train_image_dir, is_train=True)
    
    # 获取标签用于分层抽样
    labels = full_dataset.labels
    
    # 初始化交叉验证
    skf = StratifiedKFold(n_splits=Config.n_splits, shuffle=True, random_state=Config.random_state)
    
    # 存储结果
    fold_results = {}
    all_auc_scores = []
    
    print(f"Starting {Config.n_splits}-fold Cross Validation")
    print(f"Total samples: {len(full_dataset)}")
    print(f"Positive samples: {sum(labels)}, Negative samples: {len(labels) - sum(labels)}")
    
    start_time = time.time()
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(np.zeros(len(labels)), labels)):
        print(f"\n{'='*60}")
        print(f"Fold {fold + 1}/{Config.n_splits}")
        print(f"Train samples: {len(train_idx)}, Validation samples: {len(val_idx)}")
        
        # 创建数据加载器
        train_subset = Subset(full_dataset, train_idx)
        val_subset = Subset(full_dataset, val_idx)
        
        def collate_fn(batch):
            tables = {k: torch.stack([item['table'][k] for item in batch]) 
                     for k in batch[0]['table'].keys()}
            ecg_leads = torch.stack([item['ecg_leads'] for item in batch])
            labels = torch.cat([item['label'] for item in batch])
            has_image = torch.cat([item['has_image'] for item in batch])
            return {
                'table': tables, 
                'ecg_leads': ecg_leads, 
                'label': labels, 
                'has_image': has_image
            }
        
        train_loader = DataLoader(train_subset, batch_size=Config.batch_size,
                                shuffle=True, collate_fn=collate_fn)
        val_loader = DataLoader(val_subset, batch_size=Config.batch_size,
                              shuffle=False, collate_fn=collate_fn)
        
        # 初始化模型
        model = MultimodalModel().to(Config.device)
        
        # 训练当前折
        fold_auc = train_single_fold(model, train_loader, val_loader, fold, fold_results)
        all_auc_scores.append(fold_auc)
        
        print(f"Fold {fold+1} completed. Best Val AUC: {fold_auc:.4f}")
    
    # 计算总体统计
    end_time = time.time()
    total_time = end_time - start_time
    
    # 输出交叉验证结果
    print(f"\n{'='*80}")
    print(f"{Config.n_splits}-FOLD CROSS VALIDATION RESULTS")
    print(f"{'='*80}")
    
    for fold in range(Config.n_splits):
        print(f"Fold {fold+1}: Best Val AUC = {fold_results[fold]['best_val_auc']:.4f}")
    
    print(f"\nOverall Statistics:")
    print(f"Mean AUC: {np.mean(all_auc_scores):.4f} ± {np.std(all_auc_scores):.4f}")
    print(f"Max AUC: {np.max(all_auc_scores):.4f}")
    print(f"Min AUC: {np.min(all_auc_scores):.4f}")
    print(f"Total Training Time: {total_time/60:.2f} minutes")
    
    # 保存结果到文件
    results = {
        'config': {
            'n_splits': Config.n_splits,
            'epochs': Config.epochs,
            'batch_size': Config.batch_size,
            'learning_rate': Config.lr
        },
        'fold_results': fold_results,
        'overall_stats': {
            'mean_auc': float(np.mean(all_auc_scores)),
            'std_auc': float(np.std(all_auc_scores)),
            'max_auc': float(np.max(all_auc_scores)),
            'min_auc': float(np.min(all_auc_scores))
        }
    }
    
    with open('cross_validation_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    # 绘制结果图
    plot_cross_validation_results(fold_results, all_auc_scores)
    
    return results

def plot_cross_validation_results(fold_results, all_auc_scores):
    """绘制交叉验证结果图"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 1. 各折AUC比较
    axes[0, 0].bar(range(1, Config.n_splits + 1), all_auc_scores, color='skyblue', alpha=0.7)
    axes[0, 0].axhline(y=np.mean(all_auc_scores), color='red', linestyle='--', 
                      label=f'Mean AUC: {np.mean(all_auc_scores):.4f}')
    axes[0, 0].set_xlabel('Fold')
    axes[0, 0].set_ylabel('AUC')
    axes[0, 0].set_title('AUC Scores for Each Fold')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. 训练和验证AUC曲线
    for fold in range(Config.n_splits):
        axes[0, 1].plot(fold_results[fold]['history']['train_auc'], 
                       alpha=0.5, label=f'Fold {fold+1} Train' if fold == 0 else "")
        axes[0, 1].plot(fold_results[fold]['history']['val_auc'], 
                       alpha=0.5, label=f'Fold {fold+1} Val' if fold == 0 else "")
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('AUC')
    axes[0, 1].set_title('Training and Validation AUC Curves')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. 训练损失曲线
    for fold in range(Config.n_splits):
        axes[1, 0].plot(fold_results[fold]['history']['train_loss'], 
                       alpha=0.5, label=f'Fold {fold+1}' if fold == 0 else "")
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Loss')
    axes[1, 0].set_title('Training Loss Curves')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # 4. 验证集指标比较
    val_accuracies = [fold_results[fold]['final_val_metrics']['accuracy'] for fold in range(Config.n_splits)]
    val_sensitivities = [fold_results[fold]['final_val_metrics']['sensitivity'] for fold in range(Config.n_splits)]
    val_specificities = [fold_results[fold]['final_val_metrics']['specificity'] for fold in range(Config.n_splits)]
    
    x = np.arange(Config.n_splits)
    width = 0.25
    
    axes[1, 1].bar(x - width, val_accuracies, width, label='Accuracy', alpha=0.7)
    axes[1, 1].bar(x, val_sensitivities, width, label='Sensitivity', alpha=0.7)
    axes[1, 1].bar(x + width, val_specificities, width, label='Specificity', alpha=0.7)
    
    axes[1, 1].set_xlabel('Fold')
    axes[1, 1].set_ylabel('Score')
    axes[1, 1].set_title('Validation Metrics for Each Fold')
    axes[1, 1].set_xticks(x)
    axes[1, 1].set_xticklabels([f'Fold {i+1}' for i in range(Config.n_splits)])
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('cross_validation_results.png', dpi=300, bbox_inches='tight')
    plt.show()

def train_original():
    """原有的训练函数（用于对比）"""
    # [这里保留你原有的train函数内容]
    # 为了节省空间，这里省略了原有train函数的完整内容
    pass

if __name__ == "__main__":
    # 执行交叉验证
    cv_results = cross_validation()
    
    # 可选：也执行原有的训练流程进行对比
    # train_original()