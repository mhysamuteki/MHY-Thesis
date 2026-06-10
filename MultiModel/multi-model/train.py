import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, roc_auc_score, accuracy_score, confusion_matrix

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
    
    # 初始化模型
    model = MultimodalModel().to(Config.device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=Config.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=Config.epochs, eta_min=1e-6)
    
    # 混合精度训练
    scaler = torch.cuda.amp.GradScaler()
    
    best_auc = 0
    for epoch in range(Config.epochs):
        model.train()
        train_preds, train_labels = [], []
        
        for batch_idx, batch in enumerate(train_loader):
            table_data = {k: v.to(Config.device) for k, v in batch['table'].items()}
            ecg_leads = batch['ecg_leads'].to(Config.device)
            labels = batch['label'].to(Config.device).squeeze()
            has_image = batch['has_image'].to(Config.device).bool()
            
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
        
        # 验证
        model.eval()
        test_preds, test_labels = [], []
        with torch.no_grad():
            for batch in test_loader:
                table_data = {k: v.to(Config.device) for k, v in batch['table'].items()}
                ecg_leads = batch['ecg_leads'].to(Config.device)
                labels = batch['label'].to(Config.device).squeeze()
                has_image = batch['has_image'].to(Config.device).bool()
                
                outputs = model(table_data, ecg_leads, has_image)
                test_preds.append(torch.softmax(outputs, dim=1).cpu())
                test_labels.append(labels.cpu())
        
        test_y_true = torch.cat(test_labels).numpy()
        test_y_pred_prob = torch.cat(test_preds).numpy()[:, 1]
        test_metrics = calculate_metrics(test_y_true, test_y_pred_prob)
        
        print(f"\nEpoch {epoch+1}/{Config.epochs}")
        print(f"Train - AUC: {train_metrics['auc']:.4f}, Acc: {train_metrics['accuracy']:.4f}, "
              f"Sensitivity: {train_metrics['sensitivity']:.4f}, Specificity: {train_metrics['specificity']:.4f}")
        print(f"Test  - AUC: {test_metrics['auc']:.4f}, Acc: {test_metrics['accuracy']:.4f}, "
              f"Sensitivity: {test_metrics['sensitivity']:.4f}, Specificity: {test_metrics['specificity']:.4f}")
        
        if test_metrics['auc'] > best_auc:
            best_auc = test_metrics['auc']
            torch.save(model.state_dict(), 'best_swin_model.pth')
            print(f"New best model saved with AUC: {best_auc:.4f}")
