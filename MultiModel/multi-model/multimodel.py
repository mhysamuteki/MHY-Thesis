import torch
import torch.nn as nn
from config import Config
from multi_tab import VariableSelection
from multi_img import LeadTransformer, LeadSwinEncoder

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

class MultimodalModel(nn.Module):
    def __init__(self):
        super().__init__()
        
        self.numeric_features = Config.NUMERIC_FEATURES
        self.categorical_features = Config.CATEGORICAL_FEATURES_WITH_VOCABULARY
        self.feature_names = Config.FEATURE_NAMES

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
        batch_size = ecg_leads.size(0)
        
        if has_image is None or has_image.all():
            # 所有样本都有图像
            lead_features = self.lead_encoder(ecg_leads)
            ecg_feat = self.lead_transformer(lead_features)
            ecg_feat = ecg_feat.unsqueeze(1)  # [batch, 1, dim]
            
        elif has_image is not None and not has_image.any():
            # 所有样本都没有图像
            ecg_feat = torch.zeros(batch_size, 1, Config.dim, 
                                 device=table_feat.device)
            
        else:
            # 部分样本有图像
            ecg_feat = torch.zeros(batch_size, 1, Config.dim, 
                                 device=table_feat.device)
            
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