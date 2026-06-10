import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, roc_auc_score, accuracy_score, confusion_matrix
from sklearn.preprocessing import StandardScaler, LabelEncoder
from torch.utils.data import Dataset, DataLoader
import warnings
warnings.filterwarnings('ignore')

# ==================== 配置参数 ====================
class Config:
    # 数据参数
    table_dim = 51
    num_classes = 2
    
    # 路径配置
    train_table_path = 'output_csv/muti_train.csv'  
    test_table_path = 'output_csv/muti_test.csv'
    
    # ResNet 参数
    hidden_dim = 256      # 隐藏层维度
    num_blocks = 4        # ResNet块数量
    dropout_rate = 0.2    # Dropout率
    
    # 训练参数
    batch_size = 32
    epochs = 100
    lr = 1e-3
    weight_decay = 1e-4
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ==================== 特征定义 ====================
NUMERIC_FEATURES = ["Cl", "IVIGDay", "LDH", "HGB1", "MPV1", "HCT1", "PLT1", "GLB", "WBC1", "Lym1",
        "K", "Ca", "DBIL", "RDW-CV1", "RBC1", "ANC1", "P", "PDW1", "ALT", "PCT1",
        "RDW-SD1", "r-GT", "AST", "ALB", "FeverDay", "Mg", "Age", "TB", "LabTestDay",
        "Cr", "CRP1", "Na", "UN", "P-LCR1", "ESR1", "IDIL"]

CATEGORICAL_FEATURES = [    
    "Sex", "Conj", "Lips", "Limbs", "Rash", "Lymph", "DigeSys", "NervSys", "RespSys",
    "MuscSys", "ecg_is_abnormal", "Sinus Tachycardia", "sinus arrhythmia", 
    "Abnormal T Waves", "Conduction block"]

FEATURE_NAMES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET_FEATURE_NAME = "IVIG"

# ==================== ResNet 模型 ====================
class BasicBlock(nn.Module):
    """基本的ResNet块"""
    def __init__(self, in_dim, out_dim, dropout_rate=0.2):
        super(BasicBlock, self).__init__()
        self.fc1 = nn.Linear(in_dim, out_dim)
        self.bn1 = nn.BatchNorm1d(out_dim)
        self.fc2 = nn.Linear(out_dim, out_dim)
        self.bn2 = nn.BatchNorm1d(out_dim)
        self.dropout = nn.Dropout(dropout_rate)
        
        #  shortcut连接
        self.shortcut = nn.Sequential()
        if in_dim != out_dim:
            self.shortcut = nn.Sequential(
                nn.Linear(in_dim, out_dim),
                nn.BatchNorm1d(out_dim)
            )
    
    def forward(self, x):
        identity = self.shortcut(x)
        
        out = self.fc1(x)
        out = self.bn1(out)
        out = F.relu(out)
        out = self.dropout(out)
        
        out = self.fc2(out)
        out = self.bn2(out)
        out = self.dropout(out)
        
        out += identity
        out = F.relu(out)
        return out

class BottleneckBlock(nn.Module):
    """Bottleneck ResNet块 - 更深的网络使用"""
    def __init__(self, in_dim, bottleneck_dim, out_dim, dropout_rate=0.2):
        super(BottleneckBlock, self).__init__()
        # 降维
        self.fc1 = nn.Linear(in_dim, bottleneck_dim)
        self.bn1 = nn.BatchNorm1d(bottleneck_dim)
        # 瓶颈层
        self.fc2 = nn.Linear(bottleneck_dim, bottleneck_dim)
        self.bn2 = nn.BatchNorm1d(bottleneck_dim)
        # 升维
        self.fc3 = nn.Linear(bottleneck_dim, out_dim)
        self.bn3 = nn.BatchNorm1d(out_dim)
        self.dropout = nn.Dropout(dropout_rate)
        
        # shortcut连接
        self.shortcut = nn.Sequential()
        if in_dim != out_dim:
            self.shortcut = nn.Sequential(
                nn.Linear(in_dim, out_dim),
                nn.BatchNorm1d(out_dim)
            )
    
    def forward(self, x):
        identity = self.shortcut(x)
        
        out = self.fc1(x)
        out = self.bn1(out)
        out = F.relu(out)
        out = self.dropout(out)
        
        out = self.fc2(out)
        out = self.bn2(out)
        out = F.relu(out)
        out = self.dropout(out)
        
        out = self.fc3(out)
        out = self.bn3(out)
        out = self.dropout(out)
        
        out += identity
        out = F.relu(out)
        return out

class ResNetForTabular(nn.Module):
    """用于表格数据的ResNet模型"""
    def __init__(self, input_dim, num_classes, hidden_dim=256, num_blocks=4, 
                 dropout_rate=0.2, use_bottleneck=False):
        super(ResNetForTabular, self).__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.use_bottleneck = use_bottleneck
        
        # 初始投影层
        self.initial_projection = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate)
        )
        
        # ResNet块
        self.blocks = nn.ModuleList()
        
        if use_bottleneck:
            # 使用Bottleneck块
            bottleneck_dim = hidden_dim // 4
            for i in range(num_blocks):
                block = BottleneckBlock(
                    in_dim=hidden_dim,
                    bottleneck_dim=bottleneck_dim,
                    out_dim=hidden_dim,
                    dropout_rate=dropout_rate
                )
                self.blocks.append(block)
        else:
            # 使用基本块
            for i in range(num_blocks):
                block = BasicBlock(
                    in_dim=hidden_dim,
                    out_dim=hidden_dim,
                    dropout_rate=dropout_rate
                )
                self.blocks.append(block)
        
        # 全局平均池化替代品 - 全连接层
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        
        # 分类器
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim // 2, hidden_dim // 4),
            nn.BatchNorm1d(hidden_dim // 4),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim // 4, num_classes)
        )
        
        # 权重初始化
        self._initialize_weights()
    
    def _initialize_weights(self):
        """权重初始化"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        # 初始投影
        x = self.initial_projection(x)
        
        # 通过ResNet块
        for block in self.blocks:
            x = block(x)
        
        # 分类
        x = self.classifier(x)
        return x

# 简化的ResNet版本
class SimpleResNet(nn.Module):
    """简化的ResNet版本，更适合表格数据"""
    def __init__(self, input_dim, num_classes, hidden_dims=[256, 128, 64], dropout_rate=0.2):
        super(SimpleResNet, self).__init__()
        
        layers = []
        prev_dim = input_dim
        
        for i, hidden_dim in enumerate(hidden_dims):
            # 残差块
            block = nn.Sequential(
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout_rate),
                nn.Linear(hidden_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
            )
            layers.append(block)
            
            # shortcut连接
            if prev_dim != hidden_dim:
                shortcut = nn.Sequential(
                    nn.Linear(prev_dim, hidden_dim),
                    nn.BatchNorm1d(hidden_dim)
                )
            else:
                shortcut = nn.Identity()
            
            # 完整的残差单元
            residual_unit = ResidualUnit(block, shortcut)
            layers.append(residual_unit)
            
            prev_dim = hidden_dim
        
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Linear(prev_dim, num_classes)
    
    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

class ResidualUnit(nn.Module):
    """残差单元"""
    def __init__(self, block, shortcut):
        super(ResidualUnit, self).__init__()
        self.block = block
        self.shortcut = shortcut
    
    def forward(self, x):
        identity = self.shortcut(x)
        out = self.block(x)
        out += identity
        out = F.relu(out)
        return out

# ==================== 数据预处理 ====================
class TabularDataset(Dataset):
    def __init__(self, df, numeric_features, categorical_features, target, 
                 numeric_scaler=None, label_encoders=None, fit=True):
        self.df = df.copy()
        self.numeric_features = numeric_features
        self.categorical_features = categorical_features
        self.target = target
        
        # 处理缺失值
        self._handle_missing_values()
        
        # 数值特征标准化
        if fit:
            self.numeric_scaler = StandardScaler()
            self.numeric_scaler.fit(self.df[numeric_features].values)
        else:
            self.numeric_scaler = numeric_scaler
        
        # 标准化数值特征
        self.numeric_data = self.numeric_scaler.transform(self.df[numeric_features].values)
        
        # 类别特征编码
        if fit:
            self.label_encoders = {}
            for col in categorical_features:
                le = LabelEncoder()
                self.df[col] = self.df[col].fillna(self.df[col].mode()[0] if not self.df[col].mode().empty else 0)
                self.df[col] = le.fit_transform(self.df[col].astype(str))
                self.label_encoders[col] = le
        else:
            self.label_encoders = label_encoders
            for col in categorical_features:
                self.df[col] = self.df[col].fillna(self.df[col].mode()[0] if not self.df[col].mode().empty else 0)
                known_classes = set(self.label_encoders[col].classes_)
                current_values = self.df[col].astype(str)
                self.df[col] = current_values.apply(lambda x: x if x in known_classes else '0')
                self.df[col] = self.label_encoders[col].transform(self.df[col])
        
        self.categorical_data = self.df[categorical_features].values
        self.labels = self.df[target].values
        
        # 合并所有特征
        self.all_features = np.concatenate([self.numeric_data, self.categorical_data], axis=1)
        
    def _handle_missing_values(self):
        for col in self.numeric_features:
            self.df[col] = self.df[col].fillna(self.df[col].median())
        for col in self.categorical_features:
            self.df[col] = self.df[col].fillna(self.df[col].mode()[0] if not self.df[col].mode().empty else 0)
    
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        features = torch.FloatTensor(self.all_features[idx])
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        return features, label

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
    
    print(f"训练集大小: {len(train_df)}")
    print(f"测试集大小: {len(test_df)}")
    print(f"总特征数: {len(FEATURE_NAMES)}")
    
    # 创建数据集
    train_dataset = TabularDataset(
        train_df, NUMERIC_FEATURES, CATEGORICAL_FEATURES, TARGET_FEATURE_NAME, fit=True
    )
    
    test_dataset = TabularDataset(
        test_df, NUMERIC_FEATURES, CATEGORICAL_FEATURES, TARGET_FEATURE_NAME,
        numeric_scaler=train_dataset.numeric_scaler,
        label_encoders=train_dataset.label_encoders,
        fit=False
    )
    
    # 数据加载器
    train_loader = DataLoader(train_dataset, batch_size=Config.batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=Config.batch_size, shuffle=False)
    
    # 初始化模型
    input_dim = train_dataset.all_features.shape[1]
    print(f"输入维度: {input_dim}")
    
    # 选择模型
    model = ResNetForTabular(
        input_dim=input_dim,
        num_classes=Config.num_classes,
        hidden_dim=Config.hidden_dim,
        num_blocks=Config.num_blocks,
        dropout_rate=Config.dropout_rate,
        use_bottleneck=False  # 对于表格数据，基本块通常足够
    ).to(Config.device)
    
    # 打印模型信息
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"总参数数: {total_params:,}")
    print(f"可训练参数数: {trainable_params:,}")
    
    # 损失函数和优化器
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), 
        lr=Config.lr, 
        weight_decay=Config.weight_decay
    )
    
    # 学习率调度器
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=5, verbose=True
    )
    
    # 训练循环
    best_auc = 0
    patience = 10
    no_improve = 0
    
    for epoch in range(Config.epochs):
        model.train()
        train_preds, train_labels = [], []
        total_loss = 0
        
        for features, labels in train_loader:
            features = features.to(Config.device)
            labels = labels.to(Config.device)
            
            optimizer.zero_grad()
            outputs = model(features)
            loss = criterion(outputs, labels)
            loss.backward()
            
            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            total_loss += loss.item()
            train_preds.append(torch.softmax(outputs, dim=1).detach().cpu())
            train_labels.append(labels.detach().cpu())
        
        # 训练集评估
        train_y_true = torch.cat(train_labels).numpy()
        train_y_pred_prob = torch.cat(train_preds).numpy()[:, 1]
        train_metrics = calculate_metrics(train_y_true, train_y_pred_prob)
        
        # 测试集评估
        model.eval()
        test_preds, test_labels = [], []
        with torch.no_grad():
            for features, labels in test_loader:
                features = features.to(Config.device)
                labels = labels.to(Config.device)
                
                outputs = model(features)
                test_preds.append(torch.softmax(outputs, dim=1).cpu())
                test_labels.append(labels.cpu())
        
        test_y_true = torch.cat(test_labels).numpy()
        test_y_pred_prob = torch.cat(test_preds).numpy()[:, 1]
        test_metrics = calculate_metrics(test_y_true, test_y_pred_prob)
        
        # 学习率调度
        scheduler.step(test_metrics['auc'])
        
        print(f"\nEpoch {epoch+1}/{Config.epochs}")
        print(f"Loss: {total_loss/len(train_loader):.4f}")
        print(f"Train - AUC: {train_metrics['auc']:.4f}, Acc: {train_metrics['accuracy']:.4f}")
        print(f"Test  - AUC: {test_metrics['auc']:.4f}, Acc: {test_metrics['accuracy']:.4f}")
        print(f"Test  - Sensitivity: {test_metrics['sensitivity']:.4f}, Specificity: {test_metrics['specificity']:.4f}")
        
        # 早停
        if test_metrics['auc'] > best_auc:
            best_auc = test_metrics['auc']
            no_improve = 0
            torch.save({
                'model_state_dict': model.state_dict(),
                'numeric_scaler': train_dataset.numeric_scaler,
                'label_encoders': train_dataset.label_encoders,
                'config': {
                    'input_dim': input_dim,
                    'hidden_dim': Config.hidden_dim,
                    'num_blocks': Config.num_blocks
                }
            }, 'best_resnet_model.pth')
            print("模型已保存")
        else:
            no_improve += 1
            
        if no_improve >= patience:
            print(f"早停在第 {epoch+1} 轮")
            break
    
    print(f"\n最佳测试集AUC: {best_auc:.4f}")

if __name__ == "__main__":
    train()