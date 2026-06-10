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
import torch.nn.functional as F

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
    swin_embed_dim = 96
    swin_depths = [2, 2, 6, 2]
    swin_num_heads = [3, 6, 12, 24]
    swin_window_size = 7
    swin_drop_rate = 0.1
    
    # 模型参数
    dim = 256
    table_depth = 4
    fusion_depth = 2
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
    
    # 晚期融合参数
    fusion_type = 'concat_mlp'  # 'weighted_avg', 'concat_mlp', 'gated'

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
        projected = []
        for name, x in features.items():
            x = x.to(next(self.parameters()).device)
            
            if name in self.numeric_projections:
                x = x.unsqueeze(-1)
                proj = self.numeric_projections[name](x)
            else:
                vocab_size = len(CATEGORICAL_FEATURES_WITH_VOCABULARY[name])
                x = x.long().clamp(0, vocab_size-1)
                proj = self.embedding_layers[name](x)
            projected.append(proj)
        
        concat = torch.stack(projected, dim=1)
        
        v = self.grn_concat(concat.mean(dim=1))
        attn_weights = self.softmax(v).unsqueeze(-1)
        
        processed_features = []
        for i in range(self.num_features):
            processed_features.append(
                self.grns[i](concat[:, i, :]).unsqueeze(1))
        processed = torch.cat(processed_features, dim=1)
        
        return torch.sum(attn_weights * processed, dim=1)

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
        
        self.proj = None
        self._initialized = False
    
    def _initialize_projection(self, sample_features):
        if len(sample_features.shape) == 4:
            actual_dim = sample_features.shape[1]
        elif len(sample_features.shape) == 3:
            actual_dim = sample_features.shape[-1]
        else:
            flattened = sample_features.flatten(1)
            actual_dim = flattened.shape[1]
        
        self.proj = nn.Sequential(
            nn.Linear(actual_dim, Config.dim),
            nn.LayerNorm(Config.dim)
        ).to(sample_features.device)
        
        self._initialized = True
    
    def _process_features(self, features):
        if len(features.shape) == 4:
            return features.mean(dim=[2, 3])
        elif len(features.shape) == 3:
            return features.mean(dim=1)
        else:
            return features.flatten(1)
    
    def forward(self, x):
        batch_size = x.shape[0]
        x = x.view(-1, *x.shape[2:])
        
        features = self.swin.forward_features(x)
        
        if not self._initialized:
            self._initialize_projection(features)
        
        features = self._process_features(features)
        features = self.proj(features)
        
        return features.view(batch_size, 12, -1)

class LeadTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        
        self.pos_embed = nn.Parameter(torch.randn(1, 12, Config.dim) * 0.02)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=Config.dim,
            nhead=Config.ecg_num_heads,
            dim_feedforward=Config.ecg_hidden_dim,
            dropout=Config.dropout,
            activation='gelu',
            batch_first=True)
        
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=Config.ecg_transformer_layers)
        
        self.cls_token = nn.Parameter(torch.randn(1, 1, Config.dim) * 0.02)
        self.norm = nn.LayerNorm(Config.dim)
        self.proj = nn.Linear(Config.dim, Config.dim)
    
    def forward(self, x):
        batch_size = x.shape[0]
        
        with torch.cuda.amp.autocast(enabled=False):
            x = x.float()
            
            x = x + self.pos_embed
            
            cls_tokens = self.cls_token.expand(batch_size, -1, -1)
            x = torch.cat((cls_tokens, x), dim=1)
            
            x = self.transformer(x)
            cls_feature = x[:, 0]
            
            output = self.proj(self.norm(cls_feature))
        
        return output

# ==================== 多模态融合模型（晚期融合版本） ====================
class MultimodalModelLateFusion(nn.Module):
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
        
        # 各模态独立分类器
        self.table_classifier = self._build_classifier()  # 表格分类器
        self.ecg_classifier = self._build_classifier()    # ECG分类器
        
        # 晚期融合分类器
        self.fusion_classifier = nn.Sequential(
            nn.Linear(Config.num_classes * 2, Config.dim // 2),
            nn.GELU(),
            nn.Dropout(Config.dropout),
            
            nn.Linear(Config.dim // 2, Config.dim // 4),
            nn.GELU(),
            nn.Dropout(Config.dropout),
            
            nn.Linear(Config.dim // 4, Config.num_classes)
        )
        
        # 权重参数（可学习的模态权重）
        self.alpha = nn.Parameter(torch.tensor(0.5))  # 表格模态权重
        self.beta = nn.Parameter(torch.tensor(0.5))   # ECG模态权重
        
        self._print_model_info()

    def _build_classifier(self):
        """构建各模态独立的分类器"""
        return nn.Sequential(
            nn.Linear(Config.dim, Config.dim // 2),
            nn.LayerNorm(Config.dim // 2),
            nn.GELU(),
            nn.Dropout(Config.dropout),
            
            nn.Linear(Config.dim // 2, Config.dim // 4),
            nn.GELU(),
            nn.Dropout(Config.dropout),
            
            nn.Linear(Config.dim // 4, Config.num_classes)
        )

    def forward(self, table_data, ecg_leads, has_image=None):
        batch_size = table_data[list(table_data.keys())[0]].shape[0]
        
        # 1. 处理表格特征并分类
        table_feat = self.table_processor(table_data)
        table_logits = self.table_classifier(table_feat)
        
        # 2. 处理ECG特征并分类
        if has_image is None or has_image.all():
            lead_features = self.lead_encoder(ecg_leads)
            ecg_feat = self.lead_transformer(lead_features)
            ecg_logits = self.ecg_classifier(ecg_feat)
        else:
            ecg_logits = torch.zeros(
                batch_size, Config.num_classes, 
                dtype=table_logits.dtype,
                device=table_logits.device
            )
            
            if has_image.any():
                valid_indices = torch.where(has_image)[0]
                ecg_subset = ecg_leads[valid_indices]
                
                lead_features = self.lead_encoder(ecg_subset)
                ecg_feat = self.lead_transformer(lead_features)
                ecg_output = self.ecg_classifier(ecg_feat)
                
                ecg_logits[valid_indices] = ecg_output
        
        # 3. 晚期融合
        if Config.fusion_type == 'weighted_avg':
            fusion_logits = self._weighted_average_fusion(table_logits, ecg_logits, has_image)
        elif Config.fusion_type == 'concat_mlp':
            fusion_logits = self._concat_mlp_fusion(table_logits, ecg_logits, has_image)
        elif Config.fusion_type == 'gated':
            fusion_logits = self._gated_fusion(table_logits, ecg_logits, has_image)
        else:
            fusion_logits = self._concat_mlp_fusion(table_logits, ecg_logits, has_image)
        
        return {
            'fusion': fusion_logits,
            'table': table_logits,
            'ecg': ecg_logits
        }

    def _weighted_average_fusion(self, table_logits, ecg_logits, has_image):
        """加权平均融合"""
        batch_size = table_logits.shape[0]
        
        if has_image is None or has_image.all():
            alpha = torch.sigmoid(self.alpha)
            beta = torch.sigmoid(self.beta)
            weights = torch.stack([alpha, beta])
            weights = weights / weights.sum()
            
            fused_logits = weights[0] * table_logits + weights[1] * ecg_logits
        else:
            fused_logits = torch.zeros_like(table_logits)
            
            has_ecg_mask = has_image
            if has_ecg_mask.any():
                alpha = torch.sigmoid(self.alpha)
                beta = torch.sigmoid(self.beta)
                weights = torch.stack([alpha, beta])
                weights = weights / weights.sum()
                
                fused_logits[has_ecg_mask] = (
                    weights[0] * table_logits[has_ecg_mask] + 
                    weights[1] * ecg_logits[has_ecg_mask]
                )
            
            no_ecg_mask = ~has_image
            if no_ecg_mask.any():
                fused_logits[no_ecg_mask] = table_logits[no_ecg_mask]
        
        return fused_logits

    def _concat_mlp_fusion(self, table_logits, ecg_logits, has_image):
        """拼接+MLP融合"""
        batch_size = table_logits.shape[0]
        
        if has_image is None or has_image.all():
            combined = torch.cat([table_logits, ecg_logits], dim=1)
            fused_logits = self.fusion_classifier(combined)
        else:
            fused_logits = torch.zeros_like(table_logits)
            
            has_ecg_mask = has_image
            if has_ecg_mask.any():
                combined = torch.cat([
                    table_logits[has_ecg_mask], 
                    ecg_logits[has_ecg_mask]
                ], dim=1)
                fused_logits[has_ecg_mask] = self.fusion_classifier(combined)
            
            no_ecg_mask = ~has_image
            if no_ecg_mask.any():
                fused_logits[no_ecg_mask] = table_logits[no_ecg_mask]
        
        return fused_logits

    def _gated_fusion(self, table_logits, ecg_logits, has_image):
        """门控融合机制"""
        batch_size = table_logits.shape[0]
        
        if has_image is None or has_image.all():
            gate_input = torch.cat([table_logits, ecg_logits], dim=1)
            gate_weights = torch.sigmoid(
                nn.Linear(Config.num_classes * 2, 2, device=table_logits.device)(gate_input)
            )
            
            fused_logits = (
                gate_weights[:, 0:1] * table_logits + 
                gate_weights[:, 1:2] * ecg_logits
            )
        else:
            fused_logits = torch.zeros_like(table_logits)
            
            has_ecg_mask = has_image
            if has_ecg_mask.any():
                gate_input = torch.cat([
                    table_logits[has_ecg_mask], 
                    ecg_logits[has_ecg_mask]
                ], dim=1)
                gate_weights = torch.sigmoid(
                    nn.Linear(Config.num_classes * 2, 2, device=table_logits.device)(gate_input)
                )
                
                fused_logits[has_ecg_mask] = (
                    gate_weights[:, 0:1] * table_logits[has_ecg_mask] + 
                    gate_weights[:, 1:2] * ecg_logits[has_ecg_mask]
                )
            
            no_ecg_mask = ~has_image
            if no_ecg_mask.any():
                fused_logits[no_ecg_mask] = table_logits[no_ecg_mask]
        
        return fused_logits

    def _print_model_info(self):
        """打印模型信息"""
        total_params = sum(p.numel() for p in self.parameters())
        table_params = sum(p.numel() for p in self.table_classifier.parameters())
        ecg_params = sum(p.numel() for p in self.ecg_classifier.parameters())
        fusion_params = sum(p.numel() for p in self.fusion_classifier.parameters())
        
        print(f"晚期融合模型总参数: {total_params:,}")
        print(f"表格分类器参数: {table_params:,}")
        print(f"ECG分类器参数: {ecg_params:,}")
        print(f"融合分类器参数: {fusion_params:,}")
        print(f"融合类型: {Config.fusion_type}")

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
                table_features[name] = torch.tensor(value, dtype=torch.float32)
            else:
                table_features[name] = torch.tensor(row[name], dtype=torch.float32)
        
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
                        
                        if self.is_train:
                            if torch.rand(1) > 0.5:
                                img_tensor = torch.flip(img_tensor, [2])
                            angle = torch.rand(1).item() * 4 - 2
                            img_tensor = transforms.functional.rotate(img_tensor, angle)
                        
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
            'label': torch.tensor(self.labels[idx], dtype=torch.long),
            'has_image': torch.tensor(has_image, dtype=torch.bool)
        }

# ==================== 训练监控 ====================
class TrainingMonitor:
    def __init__(self):
        self.train_losses = []
        self.train_aucs = []
        self.test_aucs = []
        self.best_auc = 0
        
    def update(self, epoch, train_metrics, test_metrics, model):
        self.train_losses.append(train_metrics.get('loss', 0))
        self.train_aucs.append(train_metrics['auc'])
        self.test_aucs.append(test_metrics['auc'])
        
        print(f"\nEpoch {epoch+1}/{Config.epochs}")
        print(f"Train - Loss: {train_metrics.get('loss', 'N/A'):.4f}, "
              f"AUC: {train_metrics['auc']:.4f}, Acc: {train_metrics['accuracy']:.4f}")
        print(f"Test  - AUC: {test_metrics['auc']:.4f}, Acc: {test_metrics['accuracy']:.4f}, "
              f"Se: {test_metrics['sensitivity']:.4f}, Sp: {test_metrics['specificity']:.4f}")
        
        if test_metrics['auc'] > self.best_auc:
            self.best_auc = test_metrics['auc']
            torch.save({
                'model_state_dict': model.state_dict(),
                'epoch': epoch,
                'best_auc': self.best_auc,
                'train_metrics': train_metrics,
                'test_metrics': test_metrics
            }, 'best_late_fusion_model.pth')
            print(f"🚀 New best model saved with AUC: {self.best_auc:.4f}")

    def plot_training_curves(self):
        """绘制训练曲线"""
        plt.figure(figsize=(12, 4))
        
        plt.subplot(1, 2, 1)
        plt.plot(self.train_aucs, label='Train AUC')
        plt.plot(self.test_aucs, label='Test AUC')
        plt.xlabel('Epoch')
        plt.ylabel('AUC')
        plt.legend()
        plt.title('Training and Validation AUC')
        
        plt.subplot(1, 2, 2)
        if self.train_losses:
            plt.plot(self.train_losses, label='Train Loss')
            plt.xlabel('Epoch')
            plt.ylabel('Loss')
            plt.legend()
            plt.title('Training Loss')
        
        plt.tight_layout()
        plt.savefig('training_curves_late_fusion.png', dpi=300, bbox_inches='tight')
        plt.close()

# ==================== 训练流程 ====================
def train_epoch_late_fusion(model, train_loader, criterion, optimizer, scaler, device):
    """晚期融合模型的训练epoch"""
    model.train()
    running_loss = 0.0
    train_preds, train_labels = [], []
    
    for batch_idx, batch in enumerate(train_loader):
        table_data = {k: v.to(device) for k, v in batch['table'].items()}
        ecg_leads = batch['ecg_leads'].to(device)
        labels = batch['label'].to(device)
        has_image = batch['has_image'].to(device)
        
        with torch.cuda.amp.autocast():
            outputs_dict = model(table_data, ecg_leads, has_image)
            outputs = outputs_dict['fusion']
            loss = criterion(outputs, labels)
        
        scaler.scale(loss).backward()
        
        if (batch_idx + 1) % 2 == 0:
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
        
        running_loss += loss.item()
        
        train_preds.append(torch.softmax(outputs.detach().cpu().float(), dim=1))
        train_labels.append(labels.detach().cpu())
    
    train_y_true = torch.cat(train_labels).numpy()
    train_y_pred_prob = torch.cat(train_preds).numpy()[:, 1]
    train_metrics = calculate_metrics(train_y_true, train_y_pred_prob)
    train_metrics['loss'] = running_loss / len(train_loader)
    
    return train_metrics

def validate_late_fusion(model, test_loader, device):
    """晚期融合模型的验证"""
    model.eval()
    test_preds, test_labels = [], []
    modality_predictions = {'table': [], 'ecg': [], 'fusion': []}
    
    with torch.no_grad():
        for batch in test_loader:
            table_data = {k: v.to(device) for k, v in batch['table'].items()}
            ecg_leads = batch['ecg_leads'].to(device)
            labels = batch['label'].to(device)
            has_image = batch['has_image'].to(device)
            
            with torch.cuda.amp.autocast():
                outputs_dict = model(table_data, ecg_leads, has_image)
            
            test_preds.append(torch.softmax(outputs_dict['fusion'].cpu().float(), dim=1))
            test_labels.append(labels.cpu())
            
            # 收集各模态预测结果
            modality_predictions['table'].append(
                torch.softmax(outputs_dict['table'].cpu().float(), dim=1)
            )
            modality_predictions['ecg'].append(
                torch.softmax(outputs_dict['ecg'].cpu().float(), dim=1)
            )
            modality_predictions['fusion'].append(
                torch.softmax(outputs_dict['fusion'].cpu().float(), dim=1)
            )
    
    test_y_true = torch.cat(test_labels).numpy()
    test_y_pred_prob = torch.cat(test_preds).numpy()[:, 1]
    test_metrics = calculate_metrics(test_y_true, test_y_pred_prob)
    
    # 分析各模态性能
    print("\n各模态性能分析:")
    for modality in ['table', 'ecg', 'fusion']:
        y_pred_prob = torch.cat(modality_predictions[modality]).numpy()[:, 1]
        metrics = calculate_metrics(test_y_true, y_pred_prob)
        print(f"{modality.upper()} - AUC: {metrics['auc']:.4f}, Acc: {metrics['accuracy']:.4f}")
    
    return test_metrics

def train():
    # 加载数据
    train_df = pd.read_csv(Config.train_table_path)
    test_df = pd.read_csv(Config.test_table_path)
    
    global NUMERIC_FEATURES, CATEGORICAL_FEATURES_WITH_VOCABULARY, FEATURE_NAMES, TARGET_FEATURE_NAME
    TARGET_FEATURE_NAME = "IVIG"
    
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
    
    train_dataset = MultimodalDataset(train_df, Config.train_image_dir, is_train=True)
    test_dataset = MultimodalDataset(test_df, Config.test_image_dir, is_train=False)
    
    train_loader = DataLoader(train_dataset, batch_size=Config.batch_size,
                            shuffle=True, collate_fn=collate_fn, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=Config.batch_size,
                           collate_fn=collate_fn, num_workers=0)
    
    # 初始化模型
    model = MultimodalModelLateFusion().to(Config.device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=Config.lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=Config.epochs, eta_min=1e-6)
    
    # 混合精度训练
    scaler = torch.cuda.amp.GradScaler()
    
    # 训练监控
    monitor = TrainingMonitor()
    
    print("开始训练晚期融合模型...")
    print(f"融合类型: {Config.fusion_type}")
    print(f"设备: {Config.device}")
    
    for epoch in range(Config.epochs):
        # 训练阶段
        train_metrics = train_epoch_late_fusion(model, train_loader, criterion, optimizer, scaler, Config.device)
        
        # 验证阶段
        test_metrics = validate_late_fusion(model, test_loader, Config.device)
        
        # 更新监控器
        monitor.update(epoch, train_metrics, test_metrics, model)
        
        # 学习率调度
        scheduler.step()
        
        torch.cuda.empty_cache()
    
    # 绘制训练曲线
    monitor.plot_training_curves()
    print(f"\n训练完成! 最佳测试AUC: {monitor.best_auc:.4f}")

# ==================== 模型测试和分析 ====================
def test_model():
    """测试训练好的模型"""
    # 加载测试数据
    test_df = pd.read_csv(Config.test_table_path)
    test_dataset = MultimodalDataset(test_df, Config.test_image_dir, is_train=False)
    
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
    
    test_loader = DataLoader(test_dataset, batch_size=Config.batch_size,
                           collate_fn=collate_fn, num_workers=0)
    
    # 加载模型
    model = MultimodalModelLateFusion().to(Config.device)
    checkpoint = torch.load('best_late_fusion_model.pth', map_location=Config.device)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    print(f"加载模型完成，最佳AUC: {checkpoint['best_auc']:.4f}")
    
    # 测试
    model.eval()
    test_preds, test_labels = [], []
    modality_results = {'table': [], 'ecg': [], 'fusion': []}
    
    with torch.no_grad():
        for batch in test_loader:
            table_data = {k: v.to(Config.device) for k, v in batch['table'].items()}
            ecg_leads = batch['ecg_leads'].to(Config.device)
            labels = batch['label'].to(Config.device)
            has_image = batch['has_image'].to(Config.device)
            
            outputs_dict = model(table_data, ecg_leads, has_image)
            
            for modality in ['table', 'ecg', 'fusion']:
                probs = torch.softmax(outputs_dict[modality].cpu().float(), dim=1)
                modality_results[modality].append(probs)
            
            test_preds.append(torch.softmax(outputs_dict['fusion'].cpu().float(), dim=1))
            test_labels.append(labels.cpu())
    
    # 计算最终指标
    test_y_true = torch.cat(test_labels).numpy()
    
    print("\n最终测试结果:")
    for modality in ['table', 'ecg', 'fusion']:
        y_pred_prob = torch.cat(modality_results[modality]).numpy()[:, 1]
        metrics = calculate_metrics(test_y_true, y_pred_prob)
        print(f"{modality.upper()}模态:")
        print(f"  AUC: {metrics['auc']:.4f}")
        print(f"  准确率: {metrics['accuracy']:.4f}")
        print(f"  敏感度: {metrics['sensitivity']:.4f}")
        print(f"  特异度: {metrics['specificity']:.4f}")
        print()

if __name__ == "__main__":
    # 设置融合类型
    Config.fusion_type = 'concat_mlp'  # 可选: 'weighted_avg', 'concat_mlp', 'gated'
    
    # 训练模型
    train()
    
    # 测试模型
    test_model()