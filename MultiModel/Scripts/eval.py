import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from timm.models.swin_transformer import SwinTransformer
import numpy as np
from PIL import Image
import os
import pandas as pd
from sklearn.metrics import roc_curve, roc_auc_score, accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
import json

class Config:
    table_dim = 51
    num_classes = 2 
    
    image_dir = 'test'  
    val_table_path = 'output_csv/muti_test_img.csv'  
    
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
    
    target_height = 1500
    target_width = 224
    
    dim = 256 
    swin_embed_dim = 128
    dropout = 0.1
    heads = 8
    
    # Swin Transformer参数
    swin_depths = [2, 2, 6, 2]
    swin_num_heads = [4, 8, 16, 32]
    swin_window_size = 7
    swin_drop_rate = 0.1
    
    # ECG Transformer参数
    ecg_num_heads = 8
    ecg_hidden_dim = 512
    ecg_transformer_layers = 4
    
    # 推理参数
    batch_size = 4
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model_path = 'best_swin_model.pth'

# ==================== 定义特征名称 (与训练时一致) ====================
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

# ==================== 模型定义 (与训练时一致) ====================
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
        
        self.proj = nn.Sequential(
            nn.Linear(Config.swin_embed_dim * 8, Config.dim),
            nn.LayerNorm(Config.dim)
        )
    
    def forward(self, x):
        batch_size = x.shape[0]
        x = x.view(-1, *x.shape[2:])  # [batch*12, 3, H, W]
        
        features = self.swin.forward_features(x)  # [batch*12, embed_dim*8, H', W']
        features = features.mean(dim=[2, 3])  # 全局平均池化
        features = self.proj(features)
        
        return features.view(batch_size, 12, -1)  # [batch, 12, dim]

class LeadTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        
        self.pos_embed = nn.Parameter(torch.randn(1, 12, Config.dim) * 0.02)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=Config.dim,
            nhead=Config.ecg_num_heads,
            dim_feedforward=Config.ecg_hidden_dim,
            dropout=Config.dropout,
            activation='gelu')
        
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=Config.ecg_transformer_layers)
        
        self.cls_token = nn.Parameter(torch.randn(1, 1, Config.dim) * 0.02)
        self.norm = nn.LayerNorm(Config.dim)
        self.proj = nn.Linear(Config.dim, Config.dim)
    
    def forward(self, x):
        batch_size = x.shape[0]
        x = x + self.pos_embed
        
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        
        x = self.transformer(x)
        cls_feature = x[:, 0]
        
        return self.proj(self.norm(cls_feature))

class MultimodalModel(nn.Module):
    def __init__(self):
        super().__init__()
        
        # 使用全局定义的常量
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
        
        # ECG处理流程(Swin版本)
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

    def forward(self, table_data, ecg_leads, has_image=None):
        # 处理表格特征
        table_feat = self.table_processor(table_data)
        table_feat = table_feat.mean(dim=1).unsqueeze(1)  # [batch, 1, dim]
        
        # 处理ECG图像
        if has_image is None:
            lead_features = self.lead_encoder(ecg_leads)
            ecg_feat = self.lead_transformer(lead_features)
            ecg_feat = ecg_feat.unsqueeze(1)
        else:
            ecg_feat = torch.zeros(ecg_leads.size(0), Config.dim, 
                                 device=table_feat.device)
            if has_image.any():
                lead_features = self.lead_encoder(ecg_leads[has_image])
                ecg_feat[has_image] = self.lead_transformer(lead_features)
            ecg_feat = ecg_feat.unsqueeze(1)
        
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

# ==================== 数据加载 ====================
class MultimodalDataset(Dataset):
    def __init__(self, table_df, image_dir, transform=None, is_train=False):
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
        for name in FEATURE_NAMES:
            if name in NUMERIC_FEATURES:
                value = (row[name] - self.numeric_means[name]) / self.numeric_stds[name]
                table_features[name] = torch.FloatTensor([value])
            else:
                table_features[name] = torch.FloatTensor([row[name]])
        
        ecg_images = []
        has_image = True
        base_path = os.path.join(self.image_dir, str(row['index']))
        
        for lead in self.lead_names:
            img_path = f"{base_path}_{lead}.png"
            if os.path.exists(img_path) and os.path.getsize(img_path) > 0:
                try:
                    with Image.open(img_path) as img:
                        img = img.convert('RGB')
                        img_tensor = self._resize_lead(img, lead)
                        ecg_images.append(img_tensor)
                except (IOError, OSError) as e:
                    print(f"Error loading image {img_path}: {e}")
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
            'has_image': torch.FloatTensor([float(has_image)])
        }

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

# ==================== 计算指标 ====================
def calculate_metrics(y_true, y_pred_prob, plot_roc=True):
    # 计算ROC曲线
    fpr, tpr, thresholds = roc_curve(y_true, y_pred_prob)
    auc = roc_auc_score(y_true, y_pred_prob)
    
    # 使用约登指数(Youden's index)确定最佳阈值
    youden_index = tpr - fpr
    optimal_idx = np.argmax(youden_index)
    optimal_threshold = thresholds[optimal_idx]
    
    # 计算各项指标
    y_pred = (y_pred_prob >= optimal_threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    
    accuracy = accuracy_score(y_true, y_pred)
    sensitivity = tp / (tp + fn)
    specificity = tn / (tn + fp)
    
    # 绘制ROC曲线
    if plot_roc:
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, 
                label=f'ROC curve (AUC = {auc:.2f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.scatter(fpr[optimal_idx], tpr[optimal_idx], marker='o', color='red',
                   label=f'Optimal threshold (={optimal_threshold:.2f})')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Receiver Operating Characteristic')
        plt.legend(loc="lower right")
        plt.savefig('roc_curve.png')
        plt.close()
    
    metrics = {
        'auc': auc,
        'optimal_threshold': optimal_threshold,
        'accuracy': accuracy,
        'sensitivity': sensitivity,
        'specificity': specificity,
        'confusion_matrix': {
            'tn': int(tn),
            'fp': int(fp),
            'fn': int(fn),
            'tp': int(tp)
        },
        'roc_curve': {
            'fpr': fpr.tolist(),
            'tpr': tpr.tolist(),
            'thresholds': thresholds.tolist()
        }
    }
    
    return metrics

# ==================== 主推理函数 ====================
def inference():
    # 加载验证数据
    val_df = pd.read_csv(Config.val_table_path)
    val_dataset = MultimodalDataset(val_df, Config.image_dir, is_train=False)
    val_loader = DataLoader(val_dataset, batch_size=Config.batch_size,
                          collate_fn=collate_fn, shuffle=False)
    
    # 加载模型
    model = MultimodalModel().to(Config.device)
    model.load_state_dict(torch.load(Config.model_path, map_location=Config.device))
    model.eval()
    
    # 进行推理
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        for batch in val_loader:
            table_data = {k: v.to(Config.device) for k, v in batch['table'].items()}
            ecg_leads = batch['ecg_leads'].to(Config.device)
            labels = batch['label'].to(Config.device).squeeze()
            has_image = batch['has_image'].to(Config.device).bool()
            
            outputs = model(table_data, ecg_leads, has_image)
            probs = torch.softmax(outputs, dim=1)[:, 1].cpu().numpy()
            
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs)
    
    # 计算指标
    metrics = calculate_metrics(np.array(all_labels), np.array(all_probs))
    
    # 打印结果
    print("\nValidation Results:")
    print(f"AUC: {metrics['auc']:.4f}")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Sensitivity: {metrics['sensitivity']:.4f}")
    print(f"Specificity: {metrics['specificity']:.4f}")

if __name__ == "__main__":
    inference()