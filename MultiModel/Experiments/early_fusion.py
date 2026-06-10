import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from timm.models.swin_transformer import SwinTransformer
import numpy as np
from PIL import Image
import os
import pandas as pd
from sklearn.metrics import roc_curve, roc_auc_score, accuracy_score, confusion_matrix
import matplotlib.pyplot as plt

# ==================== 配置参数 ====================
class Config:
    # 数据参数
    table_dim = 51
    num_classes = 2  # 二分类任务
    
    # 路径配置
    train_image_dir = 'train'
    test_image_dir = 'test'
    train_table_path = 'output_csv/muti_train_img.csv'  
    test_table_path = 'output_csv/muti_test_img.csv'
    
    # 统一的目标尺寸
    target_height = 224
    target_width = 224
    
    # Swin Transformer参数
    swin_embed_dim = 96
    swin_depths = [2, 2, 6, 2]
    swin_num_heads = [3, 6, 12, 24]
    swin_window_size = 7
    swin_drop_rate = 0.1
    
    # 模型参数
    dim = 256
    fusion_dim = 512
    table_depth = 4
    heads = 8
    dropout = 0.1
    
    # ECG Transformer参数
    ecg_num_heads = 8
    ecg_hidden_dim = 512
    ecg_transformer_layers = 4
    
    # 训练参数
    batch_size = 4
    epochs = 100
    lr = 5e-5
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    mixed_precision = False

# ==================== 表格特征处理 ====================
class GatedLinearUnit(nn.Module):
    def __init__(self, units):
        super().__init__()
        self.linear = nn.Linear(units, units)
        self.sigmoid = nn.Linear(units, units)
        self.sigmoid_act = nn.Sigmoid()

    def forward(self, x):
        return self.linear(x) * self.sigmoid_act(self.sigmoid(x))

class GatedResidualNetwork(nn.Module):
    def __init__(self, units, dropout_rate):
        super().__init__()
        self.units = units
        self.elu_dense = nn.Linear(units, units)
        self.elu_act = nn.ELU()
        self.linear_dense = nn.Linear(units, units)
        self.dropout = nn.Dropout(dropout_rate)
        self.gated_linear_unit = GatedLinearUnit(units)
        self.layer_norm = nn.LayerNorm(units)
        self.project = nn.Linear(units, units) if units != units else nn.Identity()

    def forward(self, x):
        residual = x
        x = self.elu_act(self.elu_dense(x))
        x = self.linear_dense(x)
        x = self.dropout(x)
        if residual.shape[-1] != self.units:
            residual = self.project(residual)
        x = residual + self.gated_linear_unit(x)
        return self.layer_norm(x)

class VariableSelection(nn.Module):
    def __init__(self, num_features, units, dropout_rate):
        super().__init__()
        self.units = units
        self.num_features = num_features
        
        self.grns = nn.ModuleList([
            GatedResidualNetwork(units, dropout_rate) 
            for _ in range(num_features)
        ])
        
        self.grn_concat = GatedResidualNetwork(units, dropout_rate)
        self.softmax = nn.Sequential(
            nn.Linear(units, num_features),
            nn.Softmax(dim=1))
        
        self.numeric_projections = nn.ModuleDict()
        self.embedding_layers = nn.ModuleDict()

    def build_projections(self, feature_names, numeric_features, categorical_features):
        for name in feature_names:
            if name in numeric_features:
                self.numeric_projections[name] = nn.Linear(1, self.units)
            else:
                vocab_size = len(categorical_features[name])
                self.embedding_layers[name] = nn.Embedding(vocab_size, self.units)

    def forward(self, features):
        device = next(self.parameters()).device
        projected = []
        
        for name, x in features.items():
            x = x.to(device)
            
            if name in self.numeric_projections:
                x = x.unsqueeze(-1)
                proj = self.numeric_projections[name](x)
            else:
                vocab_size = len(CATEGORICAL_FEATURES_WITH_VOCABULARY[name])
                x = x.long().clamp(0, vocab_size-1)
                proj = self.embedding_layers[name](x)
            projected.append(proj)
        
        concat = torch.stack(projected, dim=1)  # [batch, num_features, units]
        
        v = self.grn_concat(concat.mean(dim=1))  # [batch, units]
        attn_weights = self.softmax(v).unsqueeze(-1)  # [batch, num_features, 1]
        
        processed_features = []
        for i in range(self.num_features):
            processed_features.append(
                self.grns[i](concat[:, i, :]).unsqueeze(1))  # [batch, 1, units]
        processed = torch.cat(processed_features, dim=1)  # [batch, num_features, units]
        
        # 这里应该返回 [batch, units]，而不是 [batch, num_features, units]
        weighted_features = torch.sum(attn_weights * processed, dim=1)  # [batch, units]
        return weighted_features

# ==================== ECG处理模块 ====================
class LeadSwinEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        
        self.swin = SwinTransformer(
            img_size=Config.target_height,
            patch_size=4,
            in_chans=3,
            embed_dim=Config.swin_embed_dim,
            depths=Config.swin_depths,
            num_heads=Config.swin_num_heads,
            window_size=Config.swin_window_size,
            drop_rate=Config.swin_drop_rate,
            num_classes=0
        )
        
        self._determine_swin_output_dim()
        
        self.proj = nn.Sequential(
            nn.Linear(self.swin_output_dim, Config.dim),
            nn.LayerNorm(Config.dim),
            nn.GELU(),
            nn.Dropout(Config.dropout)
        )
    
    def _determine_swin_output_dim(self):
        with torch.no_grad():
            dummy_input = torch.randn(1, 3, Config.target_height, Config.target_width)
            features = self.swin.forward_features(dummy_input)
            
            if len(features.shape) == 4:
                features = features.mean(dim=[2, 3])
            elif len(features.shape) == 3:
                features = features.mean(dim=1)
            
            self.swin_output_dim = features.shape[-1]
            print(f"Swin Transformer输出维度: {self.swin_output_dim}")
    
    def _extract_features(self, x):
        features = self.swin.forward_features(x)
        
        if len(features.shape) == 4:
            features = features.mean(dim=[2, 3])
        elif len(features.shape) == 3:
            features = features.mean(dim=1)
        else:
            features = features.flatten(1)
        
        return features
    
    def forward(self, x):
        batch_size = x.shape[0]
        num_leads = x.shape[1]
        
        x = x.view(-1, *x.shape[2:])
        
        features = self._extract_features(x)
        features = self.proj(features)
        
        return features.view(batch_size, num_leads, -1)

class LeadTransformer(nn.Module):
    def __init__(self, input_dim=None):
        super().__init__()
        
        if input_dim is None:
            input_dim = Config.dim
        
        self.pos_embed = nn.Parameter(torch.randn(1, 12, input_dim) * 0.02)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=input_dim,
            nhead=Config.ecg_num_heads,
            dim_feedforward=Config.ecg_hidden_dim,
            dropout=Config.dropout,
            activation='gelu',
            batch_first=True)
        
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=Config.ecg_transformer_layers)
        
        self.cls_token = nn.Parameter(torch.randn(1, 1, input_dim) * 0.02)
        self.norm = nn.LayerNorm(input_dim)
        self.proj = nn.Linear(input_dim, Config.dim)
    
    def forward(self, x):
        batch_size = x.shape[0]
        
        x = x + self.pos_embed
        
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        
        x = self.transformer(x)
        cls_feature = x[:, 0]
        cls_feature = self.norm(cls_feature)
        
        return self.proj(cls_feature)

# ==================== 早期融合模型 ====================
class EarlyFusionModel(nn.Module):
    def __init__(self):
        super().__init__()
        
        self.numeric_features = NUMERIC_FEATURES
        self.categorical_features = CATEGORICAL_FEATURES_WITH_VOCABULARY
        self.feature_names = FEATURE_NAMES

        # 表格特征处理
        self.table_processor = VariableSelection(
            num_features=Config.table_dim,
            units=Config.dim,
            dropout_rate=Config.dropout
        )
        self.table_processor.build_projections(
            self.feature_names,
            self.numeric_features,
            self.categorical_features
        )
        
        # ECG处理流程
        self.lead_encoder = LeadSwinEncoder()
        self.lead_transformer = LeadTransformer()
        
        # 早期融合网络
        self.fusion_network = nn.Sequential(
            nn.Linear(Config.dim * 2, Config.fusion_dim),
            nn.BatchNorm1d(Config.fusion_dim),
            nn.GELU(),
            nn.Dropout(Config.dropout),
            
            nn.Linear(Config.fusion_dim, Config.fusion_dim // 2),
            nn.BatchNorm1d(Config.fusion_dim // 2),
            nn.GELU(),
            nn.Dropout(Config.dropout),
            
            nn.Linear(Config.fusion_dim // 2, Config.dim),
            nn.BatchNorm1d(Config.dim),
            nn.GELU(),
            nn.Dropout(Config.dropout)
        )
        
        # 分类头
        self.classifier = nn.Sequential(
            nn.Linear(Config.dim, Config.dim // 2),
            nn.BatchNorm1d(Config.dim // 2),
            nn.GELU(),
            nn.Dropout(Config.dropout),
            
            nn.Linear(Config.dim // 2, Config.num_classes)
        )

    def forward(self, table_data, ecg_leads, has_image=None):
        # 处理表格特征
        table_feat = self.table_processor(table_data)
        print(f"表格特征维度: {table_feat.shape}")  # 应该是 [batch, dim]
        
        # 处理ECG图像
        if has_image is None:
            lead_features = self.lead_encoder(ecg_leads)
            print(f"Lead特征维度: {lead_features.shape}")  # [batch, 12, dim]
            ecg_feat = self.lead_transformer(lead_features)
            print(f"ECG特征维度: {ecg_feat.shape}")  # [batch, dim]
        else:
            ecg_feat = torch.zeros(ecg_leads.size(0), Config.dim, 
                                 dtype=torch.float32,
                                 device=ecg_leads.device)
            
            if has_image.any():
                valid_indices = has_image.squeeze()
                if valid_indices.sum() > 0:
                    ecg_subset = ecg_leads[valid_indices]
                    lead_features = self.lead_encoder(ecg_subset)
                    ecg_output = self.lead_transformer(lead_features)
                    
                    if ecg_output.dtype != ecg_feat.dtype:
                        ecg_output = ecg_output.to(ecg_feat.dtype)
                    
                    ecg_feat[valid_indices] = ecg_output
        
        # 确保两个特征都是2D [batch, dim]
        if len(table_feat.shape) > 2:
            table_feat = table_feat.mean(dim=1)  # 如果还是3D，取平均
            print(f"调整后表格特征维度: {table_feat.shape}")
        
        print(f"最终表格特征维度: {table_feat.shape}")
        print(f"最终ECG特征维度: {ecg_feat.shape}")
        
        # 早期融合：直接拼接
        fused_features = torch.cat([table_feat, ecg_feat], dim=-1)
        print(f"融合特征维度: {fused_features.shape}")
        
        # 通过融合网络
        fused_features = self.fusion_network(fused_features)
        
        # 分类
        logits = self.classifier(fused_features)
        
        return logits

# ==================== 数据加载器 ====================
class MultimodalDataset(Dataset):
    def __init__(self, table_df, image_dir, transform=None, is_train=True):
        self.table_data = table_df
        self.labels = table_df[TARGET_FEATURE_NAME].values
        self.image_dir = image_dir
        self.is_train = is_train
        
        self.lead_names = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 
                         'V1', 'V2', 'V3', 'V4', 'V5', 'V6']
        
        self.numeric_means = self.table_data[NUMERIC_FEATURES].mean()
        self.numeric_stds = self.table_data[NUMERIC_FEATURES].std() + 1e-6
        
        if 'index' not in self.table_data.columns:
            self.table_data['index'] = self.table_data.index
    
    def _find_ecg_file_for_lead(self, sample_idx, lead):
        lead_dir = os.path.join(self.image_dir, lead)
        
        if not os.path.exists(lead_dir):
            return None
        
        if isinstance(sample_idx, float):
            sample_idx = int(sample_idx)
        
        possible_filenames = [
            f"{sample_idx}.png",
            f"sample_{sample_idx}.png",
            f"{sample_idx:04d}.png",
            f"{sample_idx:03d}.png",
            f"img_{sample_idx}.png",
            f"{sample_idx:06d}.png",
            f"ecg_{sample_idx}.png",
            f"{lead}_{sample_idx}.png",
            f"{sample_idx}_{lead}.png"
        ]
        
        for filename in possible_filenames:
            img_path = os.path.join(lead_dir, filename)
            if os.path.exists(img_path) and os.path.getsize(img_path) > 0:
                return img_path
        
        try:
            files = [f for f in os.listdir(lead_dir) if f.endswith('.png')]
            for file in files:
                if str(sample_idx) in file.replace('.png', ''):
                    img_path = os.path.join(lead_dir, file)
                    if os.path.getsize(img_path) > 0:
                        return img_path
        except:
            pass
        
        return None
    
    def _resize_lead(self, img, lead):
        orig_w, orig_h = img.size
        target_size = Config.target_height
        
        ratio = min(target_size/orig_w, target_size/orig_h)
        new_w, new_h = int(orig_w * ratio), int(orig_h * ratio)
        
        img = img.resize((new_w, new_h), Image.BILINEAR)
        img_tensor = transforms.ToTensor()(img)
        
        pad_w = target_size - new_w
        pad_h = target_size - new_h
        pad_left = pad_w // 2
        pad_right = pad_w - pad_left
        pad_top = pad_h // 2
        pad_bottom = pad_h - pad_top
        
        img_tensor = torch.nn.functional.pad(
            img_tensor, (pad_left, pad_right, pad_top, pad_bottom), 
            mode='constant', value=0)
        
        img_tensor = transforms.Normalize(
            mean=[0.485, 0.456, 0.406], 
            std=[0.229, 0.224, 0.225])(img_tensor)
        
        return img_tensor
    
    def __len__(self):
        return len(self.labels)
    
    def __getitem__(self, idx):
        row = self.table_data.iloc[idx]
        sample_idx = row['index']
        
        table_features = {}
        for name in FEATURE_NAMES:
            if name in NUMERIC_FEATURES:
                value = (row[name] - self.numeric_means[name]) / self.numeric_stds[name]
                table_features[name] = torch.FloatTensor([value])
            else:
                table_features[name] = torch.FloatTensor([row[name]])
        
        ecg_images = []
        has_image = True
        loaded_leads = 0
        
        for lead in self.lead_names:
            img_path = self._find_ecg_file_for_lead(sample_idx, lead)
            
            if img_path is not None:
                try:
                    with Image.open(img_path) as img:
                        img = img.convert('RGB')
                        img_tensor = self._resize_lead(img, lead)
                        ecg_images.append(img_tensor)
                        loaded_leads += 1
                except:
                    ecg_images.append(torch.zeros(3, Config.target_height, Config.target_width))
            else:
                ecg_images.append(torch.zeros(3, Config.target_height, Config.target_width))
        
        if loaded_leads < 12:
            has_image = False
            if loaded_leads == 0:
                ecg_images = [torch.zeros(3, Config.target_height, Config.target_width) 
                            for _ in range(12)]
        
        ecg_images = torch.stack(ecg_images)
        
        return {
            'table': table_features,
            'ecg_leads': ecg_images,
            'label': torch.LongTensor([self.labels[idx]]),
            'has_image': torch.BoolTensor([has_image])
        }

# ==================== 评估指标计算 ====================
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

# ==================== 训练流程 ====================
def train_early_fusion():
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
                            shuffle=True, collate_fn=collate_fn, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=Config.batch_size,
                           collate_fn=collate_fn, num_workers=0)
    
    # 初始化模型
    model = EarlyFusionModel().to(Config.device)
    
    # 打印模型参数
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"总参数: {total_params:,}, 可训练参数: {trainable_params:,}")
    
    # 测试一个批次以确保维度正确
    print("测试模型维度...")
    model.eval()
    with torch.no_grad():
        test_batch = next(iter(train_loader))
        table_data = {k: v.to(Config.device) for k, v in test_batch['table'].items()}
        ecg_leads = test_batch['ecg_leads'].to(Config.device)
        has_image = test_batch['has_image'].to(Config.device).bool()
        
        print(f"输入表格数据形状: {table_data[list(table_data.keys())[0]].shape}")
        print(f"输入ECG数据形状: {ecg_leads.shape}")
        print(f"has_image形状: {has_image.shape}")
        
        outputs = model(table_data, ecg_leads, has_image)
        print(f"模型输出形状: {outputs.shape}")
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=Config.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=Config.epochs, eta_min=1e-6)
    
    best_auc = 0
    print("开始训练早期融合模型...")
    
    for epoch in range(Config.epochs):
        # 训练阶段
        model.train()
        train_preds, train_labels = [], []
        train_loss = 0
        
        for batch_idx, batch in enumerate(train_loader):
            table_data = {k: v.to(Config.device) for k, v in batch['table'].items()}
            ecg_leads = batch['ecg_leads'].to(Config.device)
            labels = batch['label'].to(Config.device).squeeze()
            has_image = batch['has_image'].to(Config.device).bool()
            
            optimizer.zero_grad()
            
            outputs = model(table_data, ecg_leads, has_image)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            train_preds.append(torch.softmax(outputs.float().detach().cpu(), dim=1))
            train_labels.append(labels.detach().cpu())
            train_loss += loss.item()
        
        scheduler.step()
        
        # 计算训练集指标
        train_y_true = torch.cat(train_labels).numpy()
        train_y_pred_prob = torch.cat(train_preds).numpy()[:, 1]
        train_metrics = calculate_metrics(train_y_true, train_y_pred_prob)
        
        # 验证阶段
        model.eval()
        test_preds, test_labels = [], []
        
        with torch.no_grad():
            for batch in test_loader:
                table_data = {k: v.to(Config.device) for k, v in batch['table'].items()}
                ecg_leads = batch['ecg_leads'].to(Config.device)
                labels = batch['label'].to(Config.device).squeeze()
                has_image = batch['has_image'].to(Config.device).bool()
                
                outputs = model(table_data, ecg_leads, has_image)
                
                test_preds.append(torch.softmax(outputs.float(), dim=1).cpu())
                test_labels.append(labels.cpu())
        
        test_y_true = torch.cat(test_labels).numpy()
        test_y_pred_prob = torch.cat(test_preds).numpy()[:, 1]
        test_metrics = calculate_metrics(test_y_true, test_y_pred_prob)
        
        # 输出训练结果
        avg_train_loss = train_loss / len(train_loader)
        print(f"Epoch {epoch+1}/{Config.epochs}, Loss: {avg_train_loss:.4f}")
        print(f"Train - AUC: {train_metrics['auc']:.4f}, Acc: {train_metrics['accuracy']:.4f}")
        print(f"Test  - AUC: {test_metrics['auc']:.4f}, Acc: {test_metrics['accuracy']:.4f}")
        print("-" * 60)
        
        if test_metrics['auc'] > best_auc:
            best_auc = test_metrics['auc']
            torch.save(model.state_dict(), 'best_early_fusion_model.pth')
            print(f"✓ 新的最佳模型已保存，AUC: {best_auc:.4f}")
        
        torch.cuda.empty_cache()

if __name__ == "__main__":
    train_early_fusion()