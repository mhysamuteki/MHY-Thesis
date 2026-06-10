import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from timm.models.swin_transformer import SwinTransformer
from PIL import Image
import os
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, roc_auc_score, accuracy_score, confusion_matrix
import logging
from typing import Dict, List, Optional, Tuple
import csv

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class Config:
    # 数据参数
    table_dim = 51
    num_classes = 2  # 二分类任务
    
    # 路径配置
    train_image_dir = 'G:/projects/muti-model/featureselction/greedy_train'
    test_image_dir = 'G:/projects/muti-model/featureselction/greedy_test'
    train_table_path = 'G:/projects/muti-model/output_csv/muti_train_img.csv'  
    test_table_path = 'G:/projects/muti-model/output_csv/muti_test_img.csv'
    feature_importance_path = 'G:/projects/muti-model/feature_importance.csv'  # 特征重要性文件路径
    
    # 导联特定尺寸配置
    lead_sizes = {
        'I': (1510, 214), 'II': (1486, 232), 'III': (1482, 236),
        'V1': (1518, 202), 'V2': (1522, 232), 'V3': (1516, 214),
        'V4': (1520, 270), 'V5': (1520, 234), 'V6': (1522, 232),
        'aVF': (1488, 230), 'aVR': (1482, 234), 'aVL': (1490, 250)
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
    gradient_accumulation_steps = 2  # 梯度累积步数
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 特征定义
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
    
    # 贪心特征消融实验配置
    BASE_FEATURES = ["IVIGDay", "FeverDay", "LabTestDay"]  # 基本特征
    ABLATION_EPOCHS = 50  # 消融实验的训练轮数

class FeatureAblationExperiment:
    """贪心特征消融实验类"""
    
    def __init__(self, config):
        self.config = config
        self.feature_importance = self._load_feature_importance()
        self.current_features = config.BASE_FEATURES.copy()
        self.results = []
    
    def _load_feature_importance(self) -> List[str]:
        """加载特征重要性排序"""
        try:
            if os.path.exists(self.config.feature_importance_path):
                df = pd.read_csv(self.config.feature_importance_path)
                # 假设CSV文件有两列：'feature'和'importance'
                if 'feature' in df.columns:
                    features = df['feature'].tolist()
                    logger.info(f"Loaded {len(features)} features from importance file")
                    return features
                else:
                    logger.warning("Feature importance file doesn't have 'feature' column")
            else:
                logger.warning(f"Feature importance file not found: {self.config.feature_importance_path}")
        except Exception as e:
            logger.error(f"Error loading feature importance: {e}")
        
        # 如果文件不存在或读取失败，使用默认的特征顺序（排除基本特征）
        all_features = [f for f in self.config.FEATURE_NAMES 
                      if f not in self.config.BASE_FEATURES and f != self.config.TARGET_FEATURE_NAME]
        logger.info(f"Using default feature order with {len(all_features)} features")
        return all_features
    
    def get_remaining_features(self) -> List[str]:
        """获取尚未加入的特征"""
        return [f for f in self.feature_importance if f not in self.current_features]
    
    def add_feature(self, feature: str):
        """添加特征到当前特征集"""
        if feature not in self.current_features:
            self.current_features.append(feature)
            logger.info(f"Added feature: {feature}")
    
    def get_current_feature_set(self) -> List[str]:
        """获取当前特征集"""
        return self.current_features.copy()
    
    def save_results(self, filename: str = "feature_ablation_results.csv"):
        """保存实验结果"""
        df = pd.DataFrame(self.results)
        df.to_csv(filename, index=False)
        logger.info(f"Results saved to {filename}")


class AdaptiveMultimodalDataset(Dataset):
    """支持动态特征选择的多模态数据集"""
    
    def __init__(self, table_df, image_dir, selected_features: List[str], transform=None, is_train=True):
        self.table_data = table_df
        self.labels = table_df[Config.TARGET_FEATURE_NAME].values
        self.image_dir = image_dir
        self.is_train = is_train
        self.selected_features = selected_features
        
        self.lead_names = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 
                         'V1', 'V2', 'V3', 'V4', 'V5', 'V6']
        
        # 只计算选中特征的均值和标准差
        self._update_normalization_stats()
        
        # 确保index列存在并转换为整数
        if 'index' not in self.table_data.columns:
            self.table_data['index'] = self.table_data.index
        
        self.table_data['index_int'] = self.table_data['index'].astype(int)
    
    def _update_normalization_stats(self):
        """更新归一化统计量"""
        numeric_selected = [f for f in self.selected_features if f in Config.NUMERIC_FEATURES]
        if numeric_selected:
            self.numeric_means = self.table_data[numeric_selected].mean()
            self.numeric_stds = self.table_data[numeric_selected].std() + 1e-6
        else:
            self.numeric_means = pd.Series()
            self.numeric_stds = pd.Series()
    
    def update_features(self, new_features: List[str]):
        """更新选中的特征"""
        self.selected_features = new_features
        self._update_normalization_stats()
    
    def _get_index_str(self, row):
        """统一处理索引格式，确保与图片名称匹配"""
        if 'index_int' in row:
            return str(int(row['index_int']))
        elif 'index' in row:
            index_val = row['index']
            if isinstance(index_val, float):
                return str(int(index_val))
            else:
                return str(index_val)
        else:
            return str(row.name)
    
    def _resize_lead(self, img, lead):
        orig_w, orig_h = Config.lead_sizes[lead]
        target_h = Config.target_height
        target_w = Config.target_width
        
        ratio = min(target_w/orig_w, target_h/orig_h)
        new_w, new_h = int(orig_w * ratio), int(orig_h * ratio)
        
        img = img.resize((new_w, new_h), Image.BILINEAR)
        img_tensor = transforms.ToTensor()(img)
        
        pad_w = target_w - new_w
        pad_h = target_h - new_h
        img_tensor = torch.nn.functional.pad(img_tensor, (0, pad_w, 0, pad_h), 
                                           mode='constant', value=0)
        
        img_tensor = transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                        std=[0.229, 0.224, 0.225])(img_tensor)
        return img_tensor
    
    def __len__(self):
        return len(self.labels)
    
    def __getitem__(self, idx):
        row = self.table_data.iloc[idx]
        table_features = {}
        
        # 只处理选中的特征
        for name in self.selected_features:
            if name in Config.NUMERIC_FEATURES and name in self.numeric_means:
                value = (row[name] - self.numeric_means[name]) / self.numeric_stds[name]
                table_features[name] = torch.FloatTensor([value])
            else:
                table_features[name] = torch.FloatTensor([row[name]])
        
        ecg_images = []
        has_image = True
        index_str = self._get_index_str(row)
        
        for lead in self.lead_names:
            lead_dir = os.path.join(self.image_dir, lead)
            img_path = os.path.join(lead_dir, f"{index_str}.png")
            
            if os.path.exists(img_path) and os.path.getsize(img_path) > 0:
                try:
                    with Image.open(img_path) as img:
                        img = img.convert('RGB')
                        img_tensor = self._resize_lead(img, lead)
                        
                        if self.is_train:
                            if torch.rand(1) > 0.5:
                                img_tensor = torch.flip(img_tensor, [2])
                            angle = torch.rand(1).item() * 10 - 5
                            img_tensor = transforms.functional.rotate(img_tensor, angle)
                        
                        ecg_images.append(img_tensor)
                except (IOError, OSError) as e:
                    has_image = False
                    break
            else:
                has_image = False
                break
        
        if not has_image or len(ecg_images) != 12:
            ecg_images = [torch.zeros(3, Config.target_height, Config.target_width) 
                         for _ in range(12)]
            has_image = False
        
        ecg_images = torch.stack(ecg_images)
        
        return {
            'table': table_features,
            'ecg_leads': ecg_images,
            'label': torch.LongTensor([self.labels[idx]]),
            'has_image': torch.FloatTensor([float(has_image)]),
            'original_index': index_str
        }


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
        
        # 为每个特征创建一个GRN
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

    def build_projections(self, feature_names, numeric_features, categorical_features, device=None):
        # 清空之前的投影层
        self.numeric_projections.clear()
        self.embedding_layers.clear()
        
        for name in feature_names:
            if name in numeric_features:
                self.numeric_projections[name] = nn.Linear(1, self.units)
            else:
                vocab_size = len(categorical_features[name])
                self.embedding_layers[name] = nn.Embedding(vocab_size, self.units)
        
        # 确保所有子模块都在正确的设备上
        if device is not None:
            self.to(device)

    def forward(self, features):
        if not features:  # 如果没有特征
            batch_size = 1
            if features:
                batch_size = next(iter(features.values())).shape[0]
            return torch.zeros(batch_size, self.units, device=next(self.parameters()).device)
        
        projected = []
        for name, x in features.items():
            # 确保数据在正确的设备上
            x = x.to(next(self.parameters()).device)
            
            if name in self.numeric_projections:
                x = x.unsqueeze(-1)
                proj = self.numeric_projections[name](x)
            else:
                vocab_size = len(Config.CATEGORICAL_FEATURES_WITH_VOCABULARY[name])
                x = x.long().clamp(0, vocab_size-1)
                proj = self.embedding_layers[name](x)
            projected.append(proj)
        
        concat = torch.stack(projected, dim=1)
        
        v = self.grn_concat(concat.mean(dim=1))
        attn_weights = self.softmax(v).unsqueeze(-1)
        
        processed_features = []
        for i in range(len(projected)):
            processed_features.append(
                self.grns[i](concat[:, i, :]).unsqueeze(1))
        processed = torch.cat(processed_features, dim=1)
        
        return torch.sum(attn_weights * processed, dim=1)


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
            num_classes=0  # 设置为0，我们不使用分类头
        )
        
        # 动态计算输出维度
        self.output_dim = self._get_swin_output_dim()
        logger.info(f"Swin Transformer output dimension: {self.output_dim}")
        
        # 如果输出维度不是Config.dim，添加投影层
        if self.output_dim != Config.dim:
            self.proj = nn.Sequential(
                nn.Linear(self.output_dim, Config.dim),
                nn.GELU(),
                nn.Dropout(Config.dropout),
                nn.LayerNorm(Config.dim)
            )
        else:
            self.proj = nn.Identity()
    
    def _get_swin_output_dim(self):
        """计算Swin Transformer的实际输出维度"""
        with torch.no_grad():
            # 创建测试输入
            test_input = torch.randn(1, 3, Config.target_height, Config.target_height)
            
            # 获取特征
            features = self.swin.forward_features(test_input)
            
            # 根据特征形状确定输出维度
            if features.dim() == 4:
                # 特征图格式 [batch, channels, height, width]
                return features.shape[1]  # 通道数
            elif features.dim() == 3:
                # 序列格式 [batch, seq_len, dim]
                return features.shape[-1]  # 特征维度
            else:
                # 其他情况，使用默认值
                return Config.swin_embed_dim * 8
    
    def forward(self, x):
        # 输入x的形状: [batch_size, 12, 3, height, width]
        batch_size, num_leads = x.shape[0], x.shape[1]
        
        # 重塑为 [batch_size * 12, 3, height, width]
        x = x.view(-1, 3, Config.target_height, Config.target_height)
        
        # 通过Swin Transformer
        features = self.swin.forward_features(x)
        
        # 处理特征
        if features.dim() == 4:
            # 特征图格式 [batch*12, channels, height, width]
            features = features.mean(dim=[2, 3])  # 全局平均池化
        elif features.dim() == 3:
            # 序列格式 [batch*12, seq_len, dim]
            if features.shape[1] > 1:
                features = features.mean(dim=1)  # 平均池化
            else:
                features = features.squeeze(1)
        
        # 投影到目标维度
        features = self.proj(features)
        
        # 重塑回 [batch_size, 12, dim]
        features = features.view(batch_size, num_leads, -1)
        
        return features


class LeadTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        
        # 位置编码
        self.pos_embed = nn.Parameter(torch.randn(1, 12, Config.dim) * 0.02)
        
        # Transformer编码器
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=Config.dim,
            nhead=Config.ecg_num_heads,
            dim_feedforward=Config.ecg_hidden_dim,
            dropout=Config.dropout,
            activation='gelu',
            batch_first=True
        )
        
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=Config.ecg_transformer_layers
        )
        
        # CLS token
        self.cls_token = nn.Parameter(torch.randn(1, 1, Config.dim) * 0.02)
        self.norm = nn.LayerNorm(Config.dim)
        
    def forward(self, x):
        # 输入x的形状: [batch_size, 12, dim]
        batch_size = x.shape[0]
        
        # 添加位置编码
        x = x + self.pos_embed
        
        # 添加CLS token
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        
        # 通过Transformer
        x = self.transformer(x)
        
        # 取CLS token的特征
        cls_feature = x[:, 0]
        cls_feature = self.norm(cls_feature)
        
        return cls_feature


class CrossAttention(nn.Module):
    def __init__(self, dim, heads, dropout):
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.dropout = dropout
        
        self.query = nn.Linear(dim, dim)
        self.key = nn.Linear(dim, dim)
        self.value = nn.Linear(dim, dim)
        
        self.proj = nn.Linear(dim, dim)
        self.dropout_layer = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(dim)
        
    def forward(self, x, context):
        batch_size = x.size(0)
        
        q = self.query(x)
        k = self.key(context)
        v = self.value(context)
        
        scores = torch.matmul(q, k.transpose(-2, -1)) / (self.dim ** 0.5)
        attn_weights = torch.softmax(scores, dim=-1)
        attn_weights = self.dropout_layer(attn_weights)
        
        output = torch.matmul(attn_weights, v)
        output = self.proj(output)
        output = self.dropout_layer(output)
        
        output = self.layer_norm(x + output)
        return output


class AdaptiveMultimodalModel(nn.Module):
    """支持动态特征数量的多模态模型"""
    
    def __init__(self, num_features: int):
        super().__init__()
        self.num_features = num_features
        
        # 表格特征处理
        self.table_processor = VariableSelection(
            num_features=num_features,
            units=Config.dim,
            dropout_rate=Config.dropout
        )
        
        # ECG处理流程
        self.lead_encoder = LeadSwinEncoder()
        self.lead_transformer = LeadTransformer()
        
        # 跨模态融合
        self.table_to_img_attn = CrossAttention(
            dim=Config.dim,
            heads=Config.heads,
            dropout=Config.dropout
        )
        
        self.img_to_table_attn = CrossAttention(
            dim=Config.dim,
            heads=Config.heads,
            dropout=Config.dropout
        )
        
        # 融合层
        self.fusion_proj = nn.Sequential(
            nn.Linear(Config.dim * 2, Config.dim),
            nn.GELU(),
            nn.Dropout(Config.dropout),
            nn.LayerNorm(Config.dim))
        
        # 分类头
        self.classifier = nn.Sequential(
            nn.LayerNorm(Config.dim),
            nn.Linear(Config.dim, Config.dim),
            nn.GELU(),
            nn.Dropout(Config.dropout),
            nn.Linear(Config.dim, Config.num_classes)
        )

    def update_table_processor(self, feature_names: List[str], device=None):
        """更新表格处理器以处理新的特征集"""
        self.table_processor.build_projections(
            feature_names,
            Config.NUMERIC_FEATURES,
            Config.CATEGORICAL_FEATURES_WITH_VOCABULARY,
            device=device
        )
        self.num_features = len(feature_names)

    def forward(self, table_data, ecg_leads, has_image=None):
        # 确保所有输入都在正确的设备上
        device = next(self.parameters()).device
        
        # 将表格数据移动到正确设备
        table_data_on_device = {}
        for key, value in table_data.items():
            table_data_on_device[key] = value.to(device)
        
        # 处理表格特征
        table_feat = self.table_processor(table_data_on_device)
        table_feat = table_feat.mean(dim=1).unsqueeze(1)  # [batch, 1, dim]
        
        # 处理ECG图像
        batch_size = ecg_leads.size(0)
        ecg_leads = ecg_leads.to(device)
        
        if has_image is None or (has_image is not None and has_image.all()):
            lead_features = self.lead_encoder(ecg_leads)
            ecg_feat = self.lead_transformer(lead_features)
            ecg_feat = ecg_feat.unsqueeze(1)
        elif has_image is not None and not has_image.any():
            ecg_feat = torch.zeros(batch_size, 1, Config.dim, device=device)
        else:
            ecg_feat = torch.zeros(batch_size, 1, Config.dim, device=device)
            if has_image.sum() > 0:
                valid_indices = has_image.squeeze().bool()
                lead_features = self.lead_encoder(ecg_leads[valid_indices])
                valid_ecg_feat = self.lead_transformer(lead_features)
                ecg_feat[valid_indices] = valid_ecg_feat.unsqueeze(1)
        
        # 双向交叉注意力
        table_attended = self.table_to_img_attn(table_feat, ecg_feat)
        img_attended = self.img_to_table_attn(ecg_feat, table_feat)
        
        # 特征融合和分类
        fused = torch.cat([
            table_attended.mean(dim=1), 
            img_attended.mean(dim=1)
        ], dim=-1)
        fused = self.fusion_proj(fused)
        
        return self.classifier(fused)


def calculate_metrics(y_true, y_pred_prob):
    """计算分类指标"""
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


def collate_fn(batch):
    """自定义数据批处理函数"""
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


def train_single_experiment(train_loader, test_loader, feature_set: List[str], epochs: int = Config.ABLATION_EPOCHS):
    """训练单个特征集的模型"""
    # 初始化模型
    model = AdaptiveMultimodalModel(len(feature_set)).to(Config.device)
    model.update_table_processor(feature_set, device=Config.device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=Config.lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=1e-6)
    
    scaler = torch.cuda.amp.GradScaler()
    best_auc = 0
    best_metrics = None
    
    for epoch in range(epochs):
        model.train()
        train_preds, train_labels = [], []
        total_loss = 0
        
        for batch_idx, batch in enumerate(train_loader):
            # 确保所有数据都在正确的设备上
            table_data = {k: v.to(Config.device) for k, v in batch['table'].items()}
            ecg_leads = batch['ecg_leads'].to(Config.device)
            labels = batch['label'].to(Config.device).squeeze()
            has_image = batch['has_image'].to(Config.device).bool()
            
            optimizer.zero_grad()
            
            with torch.cuda.amp.autocast():
                outputs = model(table_data, ecg_leads, has_image)
                loss = criterion(outputs, labels)
            
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            total_loss += loss.item()
            train_preds.append(torch.softmax(outputs, dim=1).detach().cpu())
            train_labels.append(labels.detach().cpu())
        
        scheduler.step()
        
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
        
        if test_metrics['auc'] > best_auc:
            best_auc = test_metrics['auc']
            best_metrics = test_metrics.copy()
        
        if (epoch + 1) % 5 == 0:
            logger.info(f"Epoch {epoch+1}/{epochs}, Loss: {total_loss/len(train_loader):.4f}, AUC: {test_metrics['auc']:.4f}")
    
    return best_auc, best_metrics


def run_greedy_feature_ablation():
    """运行贪心特征消融实验"""
    logger.info("Starting greedy feature ablation experiment...")
    
    # 加载数据
    train_df = pd.read_csv(Config.train_table_path)
    test_df = pd.read_csv(Config.test_table_path)
    
    # 初始化实验
    experiment = FeatureAblationExperiment(Config)
    
    # 初始特征集（只有基本特征）
    current_features = experiment.get_current_feature_set()
    logger.info(f"Initial feature set: {current_features}")
    
    # 训练初始模型
    train_dataset = AdaptiveMultimodalDataset(train_df, Config.train_image_dir, current_features, is_train=True)
    test_dataset = AdaptiveMultimodalDataset(test_df, Config.test_image_dir, current_features, is_train=False)
    
    train_loader = DataLoader(train_dataset, batch_size=Config.batch_size,
                            shuffle=True, collate_fn=collate_fn, num_workers=0)  # 设置为0避免多进程问题
    test_loader = DataLoader(test_dataset, batch_size=Config.batch_size,
                           collate_fn=collate_fn, num_workers=0)
    
    initial_auc, initial_metrics = train_single_experiment(train_loader, test_loader, current_features)
    
    experiment.results.append({
        'step': 0,
        'features': ','.join(current_features),
        'num_features': len(current_features),
        'auc': initial_auc,
        'accuracy': initial_metrics['accuracy'],
        'sensitivity': initial_metrics['sensitivity'],
        'specificity': initial_metrics['specificity']
    })
    
    logger.info(f"Step 0 - Features: {len(current_features)}, AUC: {initial_auc:.4f}")
    
    # 贪心添加特征
    step = 1
    remaining_features = experiment.get_remaining_features()
    
    for feature in remaining_features:
        # 添加新特征
        new_features = current_features + [feature]
        logger.info(f"Step {step} - Testing with feature: {feature}")
        logger.info(f"Current feature set: {new_features}")
        
        # 更新数据集
        train_dataset.update_features(new_features)
        test_dataset.update_features(new_features)
        
        # 训练并评估
        auc, metrics = train_single_experiment(train_loader, test_loader, new_features)
        
        # 记录结果
        experiment.results.append({
            'step': step,
            'added_feature': feature,
            'features': ','.join(new_features),
            'num_features': len(new_features),
            'auc': auc,
            'accuracy': metrics['accuracy'],
            'sensitivity': metrics['sensitivity'],
            'specificity': metrics['specificity']
        })
        
        logger.info(f"Step {step} - Features: {len(new_features)}, AUC: {auc:.4f}")
        
        # 更新当前特征集
        current_features = new_features
        step += 1
    
    # 保存结果
    experiment.save_results()
    logger.info("Feature ablation experiment completed!")
    
    # 打印最佳结果
    best_result = max(experiment.results, key=lambda x: x['auc'])
    logger.info(f"Best result - Step {best_result['step']}, AUC: {best_result['auc']:.4f}")
    logger.info(f"Best feature set: {best_result['features']}")


if __name__ == "__main__":
    # 运行贪心特征消融实验
    run_greedy_feature_ablation()