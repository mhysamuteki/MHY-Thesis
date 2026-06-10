import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, roc_auc_score, accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
from config import Config
from dataloader import MultimodalDataset
from multimodel import MultimodalModel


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

def calculate_test(y_true, y_pred_prob, optimal_threshold):
    auc = roc_auc_score(y_true, y_pred_prob)
    y_pred = (y_pred_prob >= optimal_threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    
    accuracy = accuracy_score(y_true, y_pred)
    sensitivity = tp / (tp + fn)
    specificity = tn / (tn + fp)
    
    return {
        'auc': auc,
        'accuracy': accuracy,
        'sensitivity': sensitivity,
        'specificity': specificity
    }

# ==================== 训练流程（修改版：统计ECG图像数量） ====================
def train():
    # 加载数据
    train_df = pd.read_csv(Config.train_table_path)
    test_df = pd.read_csv(Config.test_table_path)
    
    global NUMERIC_FEATURES, CATEGORICAL_FEATURES_WITH_VOCABULARY, FEATURE_NAMES, TARGET_FEATURE_NAME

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
    
    train_dataset = MultimodalDataset(train_df, Config.train_image_dir, is_train=True)
    test_dataset = MultimodalDataset(test_df, Config.test_image_dir, is_train=False)
    
    train_loader = DataLoader(train_dataset, batch_size=Config.batch_size,
                            shuffle=True, collate_fn=collate_fn)
    test_loader = DataLoader(test_dataset, batch_size=Config.batch_size,
                           collate_fn=collate_fn)
    
    # 统计总体数据信息（仅在开始时统计一次）
    print("="*60)
    print("数据集ECG图像统计")
    print("="*60)
    
    # 统计训练集ECG图像
    train_total_samples = 0
    train_ecg_samples = 0
    for batch in train_loader:
        has_image = batch['has_image']
        train_total_samples += len(has_image)
        train_ecg_samples += has_image.sum().item()
    
    # 统计测试集ECG图像
    test_total_samples = 0
    test_ecg_samples = 0
    for batch in test_loader:
        has_image = batch['has_image']
        test_total_samples += len(has_image)
        test_ecg_samples += has_image.sum().item()
    
    print(f"训练集 - 总样本: {train_total_samples}, ECG样本: {train_ecg_samples}, ECG比例: {train_ecg_samples/train_total_samples*100:.1f}%")
    print(f"测试集 - 总样本: {test_total_samples}, ECG样本: {test_ecg_samples}, ECG比例: {test_ecg_samples/test_total_samples*100:.1f}%")
    print("="*60)
    
    # 初始化模型
    model = MultimodalModel().to(Config.device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=Config.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=Config.epochs, eta_min=1e-6)
    
    # 混合精度训练
    scaler = torch.cuda.amp.GradScaler()
    
    # 用于记录ECG使用情况的文件
    ecg_stats_log = []
    
    best_auc = 0
    for epoch in range(Config.epochs):
        # ========== 训练阶段 ==========
        model.train()
        train_preds, train_labels = [], []
        
        # 每个epoch重新统计ECG使用情况
        epoch_train_total = 0
        epoch_train_ecg = 0
        epoch_train_ecg_used = 0  # 实际参与模型计算的ECG样本
        
        for batch_idx, batch in enumerate(train_loader):
            table_data = {k: v.to(Config.device) for k, v in batch['table'].items()}
            ecg_leads = batch['ecg_leads'].to(Config.device)
            labels = batch['label'].to(Config.device).squeeze()
            has_image = batch['has_image'].to(Config.device).bool()
            
            # 统计当前batch的ECG情况
            batch_size = len(has_image)
            batch_ecg_count = has_image.sum().item()
            
            epoch_train_total += batch_size
            epoch_train_ecg += batch_ecg_count
            
            # 检查模型实际使用的ECG数据
            if has_image.any():
                epoch_train_ecg_used += batch_ecg_count
            
            with torch.cuda.amp.autocast():
                outputs = model(table_data, ecg_leads, has_image)
                loss = criterion(outputs, labels)
            
            scaler.scale(loss).backward()
            
            # 梯度累积
            if (batch_idx + 1) % 2 == 0:  # 每2个batch更新一次
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
            
            train_preds.append(torch.softmax(outputs, dim=1).detach().cpu())
            train_labels.append(labels.detach().cpu())
        
        scheduler.step()
        
        # 计算训练集指标
        train_y_true = torch.cat(train_labels).numpy()
        train_y_pred_prob = torch.cat(train_preds).numpy()[:, 1]
        train_metrics = calculate_metrics(train_y_true, train_y_pred_prob)
        optimal_threshold = train_metrics['optimal_threshold']
        
        # ========== 验证阶段 ==========
        model.eval()
        test_preds, test_labels = [], []
        
        # 验证阶段的ECG统计
        epoch_test_total = 0
        epoch_test_ecg = 0
        epoch_test_ecg_used = 0
        
        with torch.no_grad():
            for batch in test_loader:
                table_data = {k: v.to(Config.device) for k, v in batch['table'].items()}
                ecg_leads = batch['ecg_leads'].to(Config.device)
                labels = batch['label'].to(Config.device).squeeze()
                has_image = batch['has_image'].to(Config.device).bool()
                
                # 统计当前batch的ECG情况
                batch_size = len(has_image)
                batch_ecg_count = has_image.sum().item()
                
                epoch_test_total += batch_size
                epoch_test_ecg += batch_ecg_count
                
                # 检查模型实际使用的ECG数据
                if has_image.any():
                    epoch_test_ecg_used += batch_ecg_count
                
                outputs = model(table_data, ecg_leads, has_image)
                test_preds.append(torch.softmax(outputs, dim=1).cpu())
                test_labels.append(labels.cpu())
        
        test_y_true = torch.cat(test_labels).numpy()
        test_y_pred_prob = torch.cat(test_preds).numpy()[:, 1]
        test_metrics = calculate_metrics(test_y_true, test_y_pred_prob)
        
        # ========== 输出结果 ==========
        print(f"\nEpoch {epoch+1}/{Config.epochs}")
        print(f"ECG统计 - 训练: {epoch_train_ecg}/{epoch_train_total} ({epoch_train_ecg/epoch_train_total*100:.1f}%), "
              f"验证: {epoch_test_ecg}/{epoch_test_total} ({epoch_test_ecg/epoch_test_total*100:.1f}%)")
        print(f"实际使用ECG - 训练: {epoch_train_ecg_used}, 验证: {epoch_test_ecg_used}")
        print(f"Train - AUC: {train_metrics['auc']:.4f}, Acc: {train_metrics['accuracy']:.4f}, "
              f"Sensitivity: {train_metrics['sensitivity']:.4f}, Specificity: {train_metrics['specificity']:.4f}")
        print(f"Test  - AUC: {test_metrics['auc']:.4f}, Acc: {test_metrics['accuracy']:.4f}, "
              f"Sensitivity: {test_metrics['sensitivity']:.4f}, Specificity: {test_metrics['specificity']:.4f}")
        
        # 记录ECG使用统计
        ecg_stats = {
            'epoch': epoch + 1,
            'train_total': epoch_train_total,
            'train_ecg': epoch_train_ecg,
            'train_ecg_ratio': epoch_train_ecg/epoch_train_total,
            'train_ecg_used': epoch_train_ecg_used,
            'test_total': epoch_test_total,
            'test_ecg': epoch_test_ecg,
            'test_ecg_ratio': epoch_test_ecg/epoch_test_total,
            'test_ecg_used': epoch_test_ecg_used,
            'train_auc': train_metrics['auc'],
            'test_auc': test_metrics['auc']
        }
        ecg_stats_log.append(ecg_stats)
        
        if test_metrics['auc'] > best_auc:
            best_auc = test_metrics['auc']
            torch.save(model.state_dict(), 'best_swin_model.pth')
            print(f"New best model saved with AUC: {best_auc:.4f}")
            
            # 保存最佳模型时的ECG统计信息
            best_ecg_stats = ecg_stats.copy()
            best_ecg_stats['best_model'] = True
    
    # ========== 训练结束后的统计分析 ==========
    print("\n" + "="*60)
    print("训练完成 - ECG使用情况分析")
    print("="*60)
    
    # 将统计信息保存到CSV文件
    ecg_stats_df = pd.DataFrame(ecg_stats_log)
    ecg_stats_df.to_csv('ecg_usage_stats.csv', index=False)
    print(f"ECG使用统计已保存到 ecg_usage_stats.csv")
    
    # 计算平均ECG使用率
    avg_train_ecg_ratio = ecg_stats_df['train_ecg_ratio'].mean()
    avg_test_ecg_ratio = ecg_stats_df['test_ecg_ratio'].mean()
    
    print(f"平均ECG使用率 - 训练: {avg_train_ecg_ratio*100:.1f}%, 验证: {avg_test_ecg_ratio*100:.1f}%")
    
    # 分析ECG使用率与性能的关系
    if len(ecg_stats_df) > 1:
        train_auc_ecg_corr = ecg_stats_df[['train_ecg_ratio', 'train_auc']].corr().iloc[0,1]
        test_auc_ecg_corr = ecg_stats_df[['test_ecg_ratio', 'test_auc']].corr().iloc[0,1]
        print(f"ECG使用率与AUC相关性 - 训练: {train_auc_ecg_corr:.3f}, 验证: {test_auc_ecg_corr:.3f}")
    
    # 找出ECG使用率最高和最低的epoch
    max_ecg_epoch = ecg_stats_df.loc[ecg_stats_df['train_ecg_ratio'].idxmax()]
    min_ecg_epoch = ecg_stats_df.loc[ecg_stats_df['train_ecg_ratio'].idxmin()]
    
    print(f"最高ECG使用率: Epoch {max_ecg_epoch['epoch']}, {max_ecg_epoch['train_ecg_ratio']*100:.1f}%, AUC: {max_ecg_epoch['test_auc']:.4f}")
    print(f"最低ECG使用率: Epoch {min_ecg_epoch['epoch']}, {min_ecg_epoch['train_ecg_ratio']*100:.1f}%, AUC: {min_ecg_epoch['test_auc']:.4f}")
    
    # 绘制ECG使用情况图表
    try:
        plt.figure(figsize=(15, 10))
        
        # 子图1: ECG使用率随epoch变化
        plt.subplot(2, 2, 1)
        plt.plot(ecg_stats_df['epoch'], ecg_stats_df['train_ecg_ratio']*100, 'b-', label='训练集', marker='o')
        plt.plot(ecg_stats_df['epoch'], ecg_stats_df['test_ecg_ratio']*100, 'r-', label='验证集', marker='s')
        plt.xlabel('Epoch')
        plt.ylabel('ECG使用率 (%)')
        plt.title('ECG图像使用率变化')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # 子图2: ECG数量随epoch变化
        plt.subplot(2, 2, 2)
        plt.plot(ecg_stats_df['epoch'], ecg_stats_df['train_ecg'], 'b-', label='训练集ECG', marker='o')
        plt.plot(ecg_stats_df['epoch'], ecg_stats_df['test_ecg'], 'r-', label='验证集ECG', marker='s')
        plt.xlabel('Epoch')
        plt.ylabel('ECG图像数量')
        plt.title('ECG图像数量变化')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # 子图3: AUC随epoch变化
        plt.subplot(2, 2, 3)
        plt.plot(ecg_stats_df['epoch'], ecg_stats_df['train_auc'], 'b-', label='训练AUC', marker='o')
        plt.plot(ecg_stats_df['epoch'], ecg_stats_df['test_auc'], 'r-', label='验证AUC', marker='s')
        plt.xlabel('Epoch')
        plt.ylabel('AUC')
        plt.title('AUC变化曲线')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # 子图4: ECG使用率 vs AUC散点图
        plt.subplot(2, 2, 4)
        plt.scatter(ecg_stats_df['train_ecg_ratio']*100, ecg_stats_df['test_auc'], 
                   alpha=0.6, c=ecg_stats_df['epoch'], cmap='viridis')
        plt.colorbar(label='Epoch')
        plt.xlabel('训练集ECG使用率 (%)')
        plt.ylabel('验证集AUC')
        plt.title('ECG使用率 vs 模型性能')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('ecg_usage_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        print("ECG使用分析图表已保存到 ecg_usage_analysis.png")
        
    except Exception as e:
        print(f"绘图时出现错误: {e}")
    
    print("="*60)
    
    return ecg_stats_df

# 增强版主函数调用
if __name__ == "__main__":
    ecg_usage_stats = train()
    print("训练完成！ECG使用统计信息已记录。")