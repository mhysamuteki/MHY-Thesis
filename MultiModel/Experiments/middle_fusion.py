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
    
    # 外积融合参数
    outer_product_reduction = 'factorization'  # 'factorization' or 'flatten'
    fusion_dim = 512
    
    # ECG Transformer参数
    ecg_num_heads = 8
    ecg_hidden_dim = 512
    ecg_transformer_layers = 4
    
    # 训练参数
    batch_size = 4
    epochs = 100
    lr = 5e-5
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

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

# ==================== 外积融合模块 ====================
class OuterProductFusion(nn.Module):
    def __init__(self, dim, reduction='factorization', output_dim=512):
        super().__init__()
        self.dim = dim
        self.reduction = reduction
        self.output_dim = output_dim
        
        if reduction == 'factorization':
            # 因子分解方法，减少参数数量
            self.factorization_net = nn.Sequential(
                nn.Linear(dim * dim, output_dim),
                nn.LayerNorm(output_dim),
                nn.GELU(),
                nn.Dropout(Config.dropout)
            )
        elif reduction == 'flatten':
            # 直接展平方法
            self.flatten_proj = nn.Sequential(
                nn.Linear(dim * dim, output_dim),
                nn.LayerNorm(output_dim),
                nn.GELU(),
                nn.Dropout(Config.dropout)
            )
        else:
            raise ValueError("reduction must be 'factorization' or 'flatten'")
    
    def forward(self, feat1, feat2):
        """
        计算两个特征的外积并融合
        
        Args:
            feat1: [batch_size, dim]
            feat2: [batch_size, dim]
            
        Returns:
            fused_feature: [batch_size, output_dim]
        """
        batch_size = feat1.size(0)
        
        # 正确的外积计算方式
        # feat1: [batch_size, dim] -> [batch_size, dim, 1]
        # feat2: [batch_size, dim] -> [batch_size, 1, dim]
        # 外积: [batch_size, dim, dim]
        outer_product = torch.matmul(feat1.unsqueeze(2), feat2.unsqueeze(1))
        
        if self.reduction == 'factorization':
            # 使用因子分解思想处理外积矩阵
            flattened = outer_product.reshape(batch_size, -1)  # [batch_size, dim*dim]
            fused = self.factorization_net(flattened)
        else:  # flatten
            flattened = outer_product.reshape(batch_size, -1)  # [batch_size, dim*dim]
            fused = self.flatten_proj(flattened)
        
        return fused

class CompactOuterProductFusion(nn.Module):
    """更紧凑的外积融合版本，减少参数数量"""
    def __init__(self, dim, output_dim=512, rank=64):
        super().__init__()
        self.dim = dim
        self.output_dim = output_dim
        self.rank = rank
        
        # 低秩分解来减少参数
        self.U = nn.Linear(dim, rank, bias=False)
        self.V = nn.Linear(dim, rank, bias=False)
        
        self.fusion_net = nn.Sequential(
            nn.Linear(rank * rank, output_dim),
            nn.LayerNorm(output_dim),
            nn.GELU(),
            nn.Dropout(Config.dropout),
            
            nn.Linear(output_dim, output_dim // 2),
            nn.GELU(),
            nn.Dropout(Config.dropout)
        )
    
    def forward(self, feat1, feat2):
        """
        使用低秩分解的外积融合
        """
        batch_size = feat1.size(0)
        
        # 低秩投影
        U_feat1 = self.U(feat1)  # [batch_size, rank]
        V_feat2 = self.V(feat2)  # [batch_size, rank]
        
        # 计算低维外积
        # U_feat1: [batch_size, rank] -> [batch_size, rank, 1]
        # V_feat2: [batch_size, rank] -> [batch_size, 1, rank]
        outer_product = torch.matmul(U_feat1.unsqueeze(2), V_feat2.unsqueeze(1))  # [batch_size, rank, rank]
        
        # 融合
        flattened = outer_product.reshape(batch_size, -1)  # [batch_size, rank*rank]
        fused = self.fusion_net(flattened)
        
        return fused

class SimpleOuterProductFusion(nn.Module):
    """简单但有效的外积融合 - 修复版本"""
    def __init__(self, dim, output_dim=512):
        super().__init__()
        self.dim = dim
        self.output_dim = output_dim
        
        # 修改：输出 output_dim 而不是 output_dim // 2
        self.fusion_net = nn.Sequential(
            nn.Linear(dim * dim, output_dim * 2),  # 先扩展维度
            nn.BatchNorm1d(output_dim * 2),
            nn.GELU(),
            nn.Dropout(Config.dropout),
            
            nn.Linear(output_dim * 2, output_dim),  # 输出 output_dim
            nn.BatchNorm1d(output_dim),
            nn.GELU(),
            nn.Dropout(Config.dropout)
        )
    
    def forward(self, feat1, feat2):
        """
        Args:
            feat1: [batch_size, dim] 或 [dim]
            feat2: [batch_size, dim] 或 [dim]
        Returns:
            fused: [batch_size, output_dim]  # 注意：现在输出是 output_dim
        """
        # 确保输入是2D张量
        if feat1.dim() == 1:
            feat1 = feat1.unsqueeze(0)  # [dim] -> [1, dim]
        if feat2.dim() == 1:
            feat2 = feat2.unsqueeze(0)  # [dim] -> [1, dim]
        
        batch_size = feat1.size(0)
        
        # 确保特征维度一致
        if feat1.size(1) != self.dim:
            if feat1.size(1) > self.dim:
                feat1 = feat1[:, :self.dim]
            else:
                pad_size = self.dim - feat1.size(1)
                feat1 = torch.nn.functional.pad(feat1, (0, pad_size), mode='constant', value=0)
        
        if feat2.size(1) != self.dim:
            if feat2.size(1) > self.dim:
                feat2 = feat2[:, :self.dim]
            else:
                pad_size = self.dim - feat2.size(1)
                feat2 = torch.nn.functional.pad(feat2, (0, pad_size), mode='constant', value=0)
        
        # 计算外积: [batch, dim, 1] @ [batch, 1, dim] -> [batch, dim, dim]
        outer_product = torch.bmm(feat1.unsqueeze(2), feat2.unsqueeze(1))
        
        # 融合: [batch, dim*dim] -> [batch, output_dim]
        flattened = outer_product.reshape(batch_size, -1)
        fused = self.fusion_net(flattened)
        
        return fused  # 现在返回 [batch_size, output_dim=512]

class BilinearFusion(nn.Module):
    """另一种外积融合方式：双线性融合"""
    def __init__(self, dim1, dim2, output_dim):
        super().__init__()
        self.bilinear = nn.Bilinear(dim1, dim2, output_dim)
        self.norm = nn.LayerNorm(output_dim)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(Config.dropout)
    
    def forward(self, feat1, feat2):
        # 确保特征维度一致
        if feat1.size(1) != dim1:
            feat1 = feat1[:, :dim1] if feat1.size(1) > dim1 else torch.nn.functional.pad(feat1, (0, dim1 - feat1.size(1)))
        if feat2.size(1) != dim2:
            feat2 = feat2[:, :dim2] if feat2.size(1) > dim2 else torch.nn.functional.pad(feat2, (0, dim2 - feat2.size(1)))
        
        fused = self.bilinear(feat1, feat2)
        fused = self.norm(fused)
        fused = self.activation(fused)
        fused = self.dropout(fused)
        return fused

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
        """
        Args:
            x: [batch_size, 12, dim]
        Returns:
            cls_feature: [batch_size, dim]
        """
        batch_size = x.shape[0]
        
        # 关键修复：在 Transformer 处理时禁用 autocast，使用 float32
        with torch.cuda.amp.autocast(enabled=False):
            # 转换为 float32 进行计算
            x = x.float()
            
            # 添加位置编码
            x = x + self.pos_embed
            
            # 添加 CLS token
            cls_tokens = self.cls_token.expand(batch_size, -1, -1)
            x = torch.cat((cls_tokens, x), dim=1)
            
            # Transformer 处理
            x = self.transformer(x)
            cls_feature = x[:, 0]
            
            # 归一化和投影
            output = self.proj(self.norm(cls_feature))
        
        # 返回时保持原始 dtype（会被 autocast 自动处理）
        return output

# ==================== 多模态融合模型（外积融合版本） ====================
class MultimodalModel(nn.Module):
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
        
        # 外积融合模块 - 使用简单但稳定的版本
        self.outer_product_fusion = SimpleOuterProductFusion(
            dim=Config.dim,
            output_dim=Config.fusion_dim
        )
        
        # 融合特征处理
        self.fusion_processor = nn.Sequential(
            nn.Linear(Config.fusion_dim, Config.dim),
            nn.LayerNorm(Config.dim),
            nn.GELU(),
            nn.Dropout(Config.dropout),
            
            nn.Linear(Config.dim, Config.dim // 2),
            nn.LayerNorm(Config.dim // 2),
            nn.GELU(),
            nn.Dropout(Config.dropout)
        )
        
        # 分类头
        self.classifier = nn.Sequential(
            nn.Linear(Config.dim // 2, Config.dim // 4),
            nn.GELU(),
            nn.Dropout(Config.dropout),
            nn.Linear(Config.dim // 4, Config.num_classes)
        )

        # 打印模型参数
        self._print_model_info()

    def _print_model_info(self):
        """打印模型参数信息"""
        total_params = sum(p.numel() for p in self.parameters())
        print(f"模型总参数: {total_params:,}")
        print(f"表格特征维度: {Config.dim}")
        print(f"ECG特征维度: {Config.dim}")
        print(f"融合维度: {Config.fusion_dim}")

    def forward(self, table_data, ecg_leads, has_image=None):
        # 处理表格特征
        table_feat = self.table_processor(table_data)  # [batch, dim]
        
        # 处理ECG图像
        if has_image is None or has_image.all():
            # 所有样本都有ECG数据
            lead_features = self.lead_encoder(ecg_leads)
            ecg_feat = self.lead_transformer(lead_features)  # [batch, dim]
        else:
            # 部分样本有ECG数据
            # 修复：使用与table_feat相同的dtype和device
            ecg_feat = torch.zeros(
                ecg_leads.size(0), Config.dim, 
                dtype=table_feat.dtype,  # 修改：使用table_feat的dtype
                device=table_feat.device  # 修改：使用table_feat的device
            )
            
            if has_image.any():
                # 处理有ECG数据的样本
                ecg_subset = ecg_leads[has_image]
                lead_features = self.lead_encoder(ecg_subset)
                ecg_output = self.lead_transformer(lead_features)
                ecg_feat[has_image] = ecg_output.to(ecg_feat.dtype)  # 添加类型转换
        
        # 外积融合
        fused_feature = self.outer_product_fusion(table_feat, ecg_feat)
        
        # 融合特征处理
        processed_fused = self.fusion_processor(fused_feature)
        
        # 分类
        logits = self.classifier(processed_fused)
        
        return logits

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

# ==================== 数据加载器 ====================
class MultimodalDataset(Dataset):
    def __init__(self, table_df, image_dir, transform=None, is_train=True):
        self.table_data = table_df
        self.labels = table_df[TARGET_FEATURE_NAME].values
        self.image_dir = image_dir
        self.is_train = is_train
        
        self.lead_names = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 
                         'V1', 'V2', 'V3', 'V4', 'V5', 'V6']
        
        # 计算数值特征的均值和标准差用于标准化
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
        
        # 模糊匹配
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
        
        # 等比例缩放
        ratio = min(target_size/orig_w, target_size/orig_h)
        new_w, new_h = int(orig_w * ratio), int(orig_h * ratio)
        
        img = img.resize((new_w, new_h), Image.BILINEAR)
        img_tensor = transforms.ToTensor()(img)
        
        # 居中填充
        pad_w = target_size - new_w
        pad_h = target_size - new_h
        pad_left = pad_w // 2
        pad_right = pad_w - pad_left
        pad_top = pad_h // 2
        pad_bottom = pad_h - pad_top
        
        img_tensor = torch.nn.functional.pad(
            img_tensor, (pad_left, pad_right, pad_top, pad_bottom), 
            mode='constant', value=0)
        
        # 标准化
        img_tensor = transforms.Normalize(
            mean=[0.485, 0.456, 0.406], 
            std=[0.229, 0.224, 0.225])(img_tensor)
        
        return img_tensor
    
    def __len__(self):
        return len(self.labels)
    
    def __getitem__(self, idx):
        row = self.table_data.iloc[idx]
        sample_idx = row['index']
        
        # 处理表格特征 - 修复：返回标量而不是[1]形状的张量
        table_features = {}
        for name in FEATURE_NAMES:
            if name in NUMERIC_FEATURES:
                value = (row[name] - self.numeric_means[name]) / self.numeric_stds[name]
                # 修改这里：使用 tensor() 而不是 FloatTensor([value])
                table_features[name] = torch.tensor(value, dtype=torch.float32)
            else:
                # 修改这里：使用 tensor() 而不是 FloatTensor([value])
                table_features[name] = torch.tensor(row[name], dtype=torch.float32)
        
        # 加载ECG图像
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
                        
                        # 数据增强（仅训练时）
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
        
        # 判断是否有完整的ECG数据
        if loaded_leads < 12:
            has_image = False
            if loaded_leads == 0:
                ecg_images = [torch.zeros(3, Config.target_height, Config.target_width) 
                            for _ in range(12)]
        
        ecg_images = torch.stack(ecg_images)
        
        return {
            'table': table_features,
            'ecg_leads': ecg_images,
            'label': torch.tensor(self.labels[idx], dtype=torch.long),  # 也修改这个
            'has_image': torch.tensor(has_image, dtype=torch.bool)  # 也修改这个
        }

# ==================== 训练流程 ====================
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
        # 修复：使用 stack 来处理标量张量
        tables = {k: torch.stack([item['table'][k] for item in batch]) 
                for k in batch[0]['table'].keys()}
        ecg_leads = torch.stack([item['ecg_leads'] for item in batch])
        labels = torch.stack([item['label'] for item in batch])  # 从 cat 改为 stack
        has_image = torch.stack([item['has_image'] for item in batch])  # 从 cat 改为 stack
        
        return {
            'table': tables, 
            'ecg_leads': ecg_leads, 
            'label': labels,  # 现在是 [batch_size] 而不是 [batch_size, 1]
            'has_image': has_image
        }
    
    train_dataset = MultimodalDataset(train_df, Config.train_image_dir, is_train=True)
    test_dataset = MultimodalDataset(test_df, Config.test_image_dir, is_train=False)
    
    train_loader = DataLoader(train_dataset, batch_size=Config.batch_size,
                            shuffle=True, collate_fn=collate_fn, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=Config.batch_size,
                           collate_fn=collate_fn, num_workers=0)
    
    # 初始化模型
    model = MultimodalModel().to(Config.device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=Config.lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=Config.epochs, eta_min=1e-6)
    
    # 混合精度训练
    scaler = torch.cuda.amp.GradScaler()
    
    best_auc = 0
    for epoch in range(Config.epochs):
        # 训练阶段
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
            
            train_preds.append(torch.softmax(outputs.float().detach().cpu(), dim=1))
            train_labels.append(labels.detach().cpu())
            
            scaler.scale(loss).backward()
            
            if (batch_idx + 1) % 2 == 0:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
        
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
                
                with torch.cuda.amp.autocast():
                    outputs = model(table_data, ecg_leads, has_image)
                
                test_preds.append(torch.softmax(outputs.float(), dim=1).cpu())
                test_labels.append(labels.cpu())
        
        test_y_true = torch.cat(test_labels).numpy()
        test_y_pred_prob = torch.cat(test_preds).numpy()[:, 1]
        test_metrics = calculate_metrics(test_y_true, test_y_pred_prob)
        
        # 输出训练结果
        print(f"Epoch {epoch+1}/{Config.epochs}")
        print(f"Train - AUC: {train_metrics['auc']:.4f}, Acc: {train_metrics['accuracy']:.4f}, "
              f"Sensitivity: {train_metrics['sensitivity']:.4f}, Specificity: {train_metrics['specificity']:.4f}")
        print(f"Test  - AUC: {test_metrics['auc']:.4f}, Acc: {test_metrics['accuracy']:.4f}, "
              f"Sensitivity: {test_metrics['sensitivity']:.4f}, Specificity: {test_metrics['specificity']:.4f}")
        
        if test_metrics['auc'] > best_auc:
            best_auc = test_metrics['auc']
            torch.save(model.state_dict(), 'best_swin_outer_product_model.pth')
            print(f"New best model saved with AUC: {best_auc:.4f}")
        
        torch.cuda.empty_cache()

if __name__ == "__main__":
    train()