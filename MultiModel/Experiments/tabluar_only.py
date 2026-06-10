import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, roc_auc_score, accuracy_score, confusion_matrix

# ==================== 配置参数 ====================
class Config:
    # 数据参数
    table_dim = 51
    num_classes = 2  # 二分类任务
    
    # 路径配置
    train_table_path = 'output_csv/muti_train.csv'  
    test_table_path = 'output_csv/muti_test.csv'
    
    # 模型参数
    dim = 256          # 特征维度
    table_depth = 4    # Transformer层数
    heads = 8          # 注意力头数
    dropout = 0.1
    
    # 训练参数
    batch_size = 32    # 纯表格数据可用更大batch
    epochs = 100
    lr = 5e-5          # 学习率可适当增大
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ==================== 表格特征处理 ====================

NUMERIC_FEATURES = ["Cl", "IVIGDay", "LDH", "HGB1", "MPV1", "HCT1", "PLT1", "GLB", "WBC1", "Lym1",
        "K", "Ca", "DBIL", "RDW-CV1", "RBC1", "ANC1", "P", "PDW1", "ALT", "PCT1",
        "RDW-SD1", "r-GT", "AST", "ALB", "FeverDay", "Mg", "Age", "TB", "LabTestDay",
        "Cr", "CRP1", "Na", "UN", "P-LCR1", "ESR1", "IDIL"]

CATEGORICAL_FEATURES_WITH_VOCABULARY = {    
    "Sex": [0,1], "Conj": [0,1], "Lips": [0,1], "Limbs": [0,1], "Rash": [0,1], 
    "Lymph": [0,1], "DigeSys": [0,1], "NervSys": [0,1], "RespSys": [0,1],
    "MuscSys": [0,1], "ecg_is_abnormal": [0,1], "Sinus Tachycardia": [0,1], 
    "sinus arrhythmia": [0,1], "Abnormal T Waves": [0,1], "Conduction block": [0,1]}

FEATURE_NAMES = NUMERIC_FEATURES + list(CATEGORICAL_FEATURES_WITH_VOCABULARY.keys())
TARGET_FEATURE_NAME = "IVIG"


class GatedLinearUnit(nn.Module):
    def __init__(self, units):
        super().__init__()
        self.linear = nn.Linear(units, units)
        self.sigmoid = nn.Linear(units, units)
        self.sigmoid_act = nn.Sigmoid()
    def forward(self, x):
        return self.linear(x) * self.sigmoid_act(self.sigmoid(x))

class GatedResidualNetwork(nn.Module):
    def __init__(self, input_dim, units, dropout_rate):
        super().__init__()
        self.units = units
        self.elu_dense = nn.Linear(input_dim, units)
        self.elu_act = nn.ELU()
        self.linear_dense = nn.Linear(units, units)
        self.dropout = nn.Dropout(dropout_rate)
        self.glu = GatedLinearUnit(units)
        self.layer_norm = nn.LayerNorm(units)
        self.project = nn.Linear(input_dim, units) if input_dim != units else nn.Identity()

    def forward(self, x):
        residual = self.project(x)
        x = self.elu_act(self.elu_dense(x))
        x = self.linear_dense(x)
        x = self.dropout(x)
        x = residual + self.glu(x)
        return self.layer_norm(x)

class VariableSelection(nn.Module):
    def __init__(self, num_features, units, dropout_rate, numeric_features, categorical_features):
        super().__init__()
        self.num_features = num_features
        self.units = units
        self.numeric_features = numeric_features
        self.categorical_features = categorical_features

        # 每个特征独立的 GRN
        self.grns = nn.ModuleList([GatedResidualNetwork(units, units, dropout_rate)
                                   for _ in range(num_features)])
        self.grn_concat = GatedResidualNetwork(units, units, dropout_rate)
        self.softmax = nn.Sequential(nn.Linear(units, num_features), nn.Softmax(dim=1))

        # 投影层
        self.numeric_projections = nn.ModuleDict({
            name: nn.Linear(1, units) for name in numeric_features
        })
        self.embedding_layers = nn.ModuleDict({
            name: nn.Embedding(len(vocab), units) for name, vocab in categorical_features.items()
        })

    def forward(self, features):
        projected = []
        for name in FEATURE_NAMES:
            x = features[name].to(next(self.parameters()).device)
            if name in self.numeric_projections:
                proj = self.numeric_projections[name](x.unsqueeze(-1))  # [B,1] -> [B, units]
            else:
                idx = x.long().clamp(0, len(self.categorical_features[name])-1)
                proj = self.embedding_layers[name](idx)  # [B, units]
            projected.append(proj)

        concat = torch.stack(projected, dim=1)  # [B, num_features, units]
        v = self.grn_concat(concat.mean(dim=1))  # [B, units]
        attn_weights = self.softmax(v).unsqueeze(-1)  # [B, num_features, 1]

        processed_features = [self.grns[i](concat[:, i, :]).unsqueeze(1)
                              for i in range(self.num_features)]
        processed = torch.cat(processed_features, dim=1)
        return torch.sum(attn_weights * processed, dim=1)  # [B, units]

# ==================== 纯表格模型 ====================
class TabularModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.table_processor = VariableSelection(
            num_features=Config.table_dim,
            units=Config.dim,
            dropout_rate=Config.dropout,
            numeric_features=NUMERIC_FEATURES,
            categorical_features=CATEGORICAL_FEATURES_WITH_VOCABULARY
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(Config.dim),
            nn.Linear(Config.dim, Config.dim),
            nn.GELU(),
            nn.Dropout(Config.dropout),
            nn.Linear(Config.dim, Config.num_classes)
        )

    def forward(self, table_data):
        features = self.table_processor(table_data)
        return self.classifier(features)

# ==================== 数据加载 ====================
class TabularDataset(Dataset):
    def __init__(self, table_df):
        self.table_data = table_df
        self.labels = table_df[TARGET_FEATURE_NAME].astype(int).values
        self.numeric_means = table_df[NUMERIC_FEATURES].mean()
        self.numeric_stds = table_df[NUMERIC_FEATURES].std() + 1e-6

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        row = self.table_data.iloc[idx]
        table_features = {}
        for name in FEATURE_NAMES:
            if name in NUMERIC_FEATURES:
                value = (row[name] - self.numeric_means[name]) / self.numeric_stds[name]
                table_features[name] = torch.tensor(value, dtype=torch.float)
            else:
                table_features[name] = torch.tensor(int(row[name]), dtype=torch.long)
        return {'table': table_features, 'label': int(self.labels[idx])}
# ==================== 训练流程 ====================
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
    
    FEATURE_NAMES = NUMERIC_FEATURES + list(CATEGORICAL_FEATURES_WITH_VOCABULARY.keys())
    TARGET_FEATURE_NAME = "IVIG"
    
    def collate_fn(batch):
        tables = {}
        for name in FEATURE_NAMES:
            if name in NUMERIC_FEATURES:
                tables[name] = torch.stack([item['table'][name] for item in batch]).float().to(Config.device)
            else:
                tables[name] = torch.stack([item['table'][name] for item in batch]).long().to(Config.device)
        labels = torch.tensor([item['label'] for item in batch], dtype=torch.long).to(Config.device)
        return {'table': tables, 'label': labels}
    
    train_dataset = TabularDataset(train_df)
    test_dataset = TabularDataset(test_df)
    
    train_loader = DataLoader(train_dataset, batch_size=Config.batch_size, shuffle=True, collate_fn=collate_fn)
    test_loader = DataLoader(test_dataset, batch_size=Config.batch_size, collate_fn=collate_fn)
    
    # 初始化模型
    model = TabularModel().to(Config.device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=Config.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=Config.epochs)
    
    best_auc = 0
    for epoch in range(Config.epochs):
        model.train()
        train_preds, train_labels = [], []
        
        for batch in train_loader:
            table_data = {k: v.to(Config.device) for k, v in batch['table'].items()}
            labels = batch['label'].to(Config.device)
            
            optimizer.zero_grad()
            outputs = model(table_data)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            train_preds.append(torch.softmax(outputs, dim=1).detach().cpu())
            train_labels.append(labels.detach().cpu())
        
        scheduler.step()
        
        # 计算训练集指标
        train_y_true = torch.cat(train_labels).numpy()
        train_y_pred_prob = torch.cat(train_preds).numpy()[:, 1]
        train_metrics = calculate_metrics(train_y_true, train_y_pred_prob)
        
        # 验证
        model.eval()
        test_preds, test_labels = [], []
        with torch.no_grad():
            for batch in test_loader:
                table_data = {k: v.to(Config.device) for k, v in batch['table'].items()}
                labels = batch['label'].to(Config.device).squeeze()
                
                outputs = model(table_data)
                test_preds.append(torch.softmax(outputs, dim=1).cpu())
                test_labels.append(labels.cpu())
        
        test_y_true = torch.cat(test_labels).numpy()
        test_y_pred_prob = torch.cat(test_preds).numpy()[:, 1]
        test_metrics = calculate_metrics(test_y_true, test_y_pred_prob)
        
        print(f"\nEpoch {epoch+1}/{Config.epochs}")
        print(f"Train - AUC: {train_metrics['auc']:.4f}, Acc: {train_metrics['accuracy']:.4f},Spe: {train_metrics['specificity']:.4f},Sen: {train_metrics['sensitivity']:.4f}")
        print(f"Test  - AUC: {test_metrics['auc']:.4f}, Acc: {test_metrics['accuracy']:.4f},Spe: {test_metrics['specificity']:.4f},Sen: {test_metrics['sensitivity']:.4f}")
        
        if test_metrics['auc'] > best_auc:
            best_auc = test_metrics['auc']
            torch.save(model.state_dict(), 'best_tabular_model.pth')
            print("save")

if __name__ == "__main__":
    train()