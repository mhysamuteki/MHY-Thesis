import torch
import torch.nn as nn
from timm.models.swin_transformer import SwinTransformer
from config import Config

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
        print(f"Swin Transformer output dimension: {self.output_dim}")
        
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