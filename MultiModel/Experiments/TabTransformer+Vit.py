import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from timm.models.vision_transformer import VisionTransformer
from sklearn.metrics import roc_auc_score, accuracy_score, confusion_matrix
import numpy as np
from PIL import Image
import os
from sklearn.model_selection import train_test_split
from einops import rearrange, repeat
from collections import defaultdict
import pandas as pd

# ==================== 配置参数 ====================
class Config:
    # 数据参数
    table_dim = 53  # 根据实际数据调整
    num_classes = 2  # 根据实际数据调整
    image_size = 224
    
    # 路径配置
    train_image_dir = 'data/train'  # 训练集图片目录
    test_image_dir = 'data/test'    # 测试集图片目录
    train_table_path = 'data/muti_train_sds2.xlsx'  # 训练集表格路径
    test_table_path = 'data/muti_test.xlsx'    # 测试集表格路径
    image_ext = '.png'  # 图片扩展名
    
    # Transformer参数
    dim = 256  # 统一特征维度
    table_depth = 4 # 表格Transformer层数
    fusion_depth = 2  # 融合层数
    heads = 8  # 注意力头数
    mlp_ratio = 4  # MLP扩展比例
    dropout = 0.1
    
    # 训练参数
    batch_size = 32
    epochs = 100
    lr = 3e-5
    weight_decay = 1e-6
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ==================== 交叉注意力模块 ====================
class CrossModalAttention(nn.Module):
    """跨模态交叉注意力层"""
    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(Config.dim, Config.dim)
        self.k_proj = nn.Linear(Config.dim, Config.dim)
        self.v_proj = nn.Linear(Config.dim, Config.dim)
        self.softmax = nn.Softmax(dim=-1)
        self.dropout = nn.Dropout(Config.dropout)

    def forward(self, x1, x2):
        """
        参数:
            x1: 模态1特征 [batch, dim]
            x2: 模态2特征 [batch, dim]
        返回:
            加权后的特征 [batch, dim]
        """
        q = self.q_proj(x1).unsqueeze(1)  # [batch, 1, dim]
        k = self.k_proj(x2).unsqueeze(1)  # [batch, 1, dim]
        v = self.v_proj(x2).unsqueeze(1)  # [batch, 1, dim]

        scores = torch.matmul(q, k.transpose(-2, -1)) / (Config.dim ** 0.5)
        attn = self.softmax(scores)
        attn = self.dropout(attn)
        output = torch.matmul(attn, v).squeeze(1)
        return output

# ==================== 模型架构 ====================
class TableTransformer(nn.Module):
    """处理表格数据的Transformer编码器"""
    def __init__(self, input_dim):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, Config.dim)
        self.cls_token = nn.Parameter(torch.randn(1, 1, Config.dim))
        self.pos_embed = nn.Parameter(torch.randn(1, 1, Config.dim))
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=Config.dim,
            nhead=Config.heads,
            dim_feedforward=Config.dim*Config.mlp_ratio,
            dropout=Config.dropout,
            activation='gelu',
            batch_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=Config.table_depth)
    
    def forward(self, x):
        x = self.input_proj(x).unsqueeze(1)  # [batch, 1, dim]
        cls_tokens = self.cls_token.expand(x.size(0), -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)
        x = x + self.pos_embed
        x = self.encoder(x)
        return x[:, 0]  # 返回CLS token

class MultimodalTransformer(nn.Module):
    """带交叉注意力的多模态Transformer"""
    def __init__(self):
        super().__init__()
        # 表格编码器
        self.table_encoder = TableTransformer(Config.table_dim)
        
        # 图像编码器 (ViT)
        self.img_encoder = VisionTransformer(
            img_size=Config.image_size,
            patch_size=16,
            in_chans=3,
            embed_dim=Config.dim,
            depth=Config.table_depth,
            num_heads=Config.heads,
            mlp_ratio=Config.mlp_ratio,
            num_classes=0  # 不包含分类头
        )
        
        # 模态缺失嵌入
        self.missing_emb = nn.ParameterDict({
            'table': nn.Parameter(torch.randn(1, Config.dim)),
            'image': nn.Parameter(torch.randn(1, Config.dim))
        })
        
        # 交叉注意力层
        self.cross_attn_table_to_img = CrossModalAttention()
        self.cross_attn_img_to_table = CrossModalAttention()
        
        # 分类头
        self.classifier = nn.Sequential(
            nn.LayerNorm(Config.dim * 2),  # 注意维度变化
            nn.Linear(Config.dim * 2, Config.dim),
            nn.GELU(),
            nn.Dropout(Config.dropout),
            nn.Linear(Config.dim, Config.num_classes))
    
    def forward(self, table, image, has_image=None):
        # 处理表格特征
        table_feat = self.table_encoder(table)
        
        # 处理图像特征
        if has_image is None:
            img_feat = self.img_encoder(image)
        else:
            has_image = has_image.squeeze(-1).bool()  # [batch_size]
            batch_size = table.size(0)
            
            # 初始化所有为missing embedding
            img_feat = self.missing_emb['image'].expand(batch_size, -1)
            
            # 处理存在的图像
            if has_image.any():
                # 计算有效图像特征
                valid_feats = self.img_encoder(image[has_image])
                
                # 创建完整特征张量（确保与img_feat形状一致）
                full_feats = torch.zeros_like(img_feat)
                full_feats[has_image] = valid_feats
                
                # 直接使用更新后的特征，不再需要torch.where
                img_feat = full_feats

        # 交叉注意力融合
        table_to_img = self.cross_attn_table_to_img(table_feat, img_feat)
        img_to_table = self.cross_attn_img_to_table(img_feat, table_feat)
        
        # 分类
        return self.classifier(torch.cat([table_to_img, img_to_table], dim=1))

# ==================== 数据加载 ====================
class MultimodalDataset(Dataset):
    def __init__(self, table_data, indices, labels, image_dir, transform=None):
        self.table_data = table_data.values if isinstance(table_data, pd.DataFrame) else table_data
        self.indices = np.array(indices)
        self.labels = np.array(labels)
        self.image_dir = image_dir
        self.transform = transform or self.get_default_transform()
        self.table_mean = torch.FloatTensor(self.table_data.mean(axis=0))
        self.table_std = torch.FloatTensor(self.table_data.std(axis=0) + 1e-6)
    
    def __len__(self):
        return len(self.labels)
    
    def __getitem__(self, idx):
        table = (torch.FloatTensor(self.table_data[idx]) - self.table_mean) / self.table_std
        label = torch.LongTensor([self.labels[idx]]).squeeze()
        
        img_path = os.path.join(self.image_dir, f"{self.indices[idx]}{Config.image_ext}")
        has_image = os.path.exists(img_path)
        
        if has_image:
            try:
                image = Image.open(img_path).convert('RGB')
                image = self.transform(image)
            except:
                image = torch.zeros(3, Config.image_size, Config.image_size)
                has_image = False
        else:
            image = torch.zeros(3, Config.image_size, Config.image_size)
        
        return {
            'table': table,
            'image': image,
            'label': label,
            'has_image': torch.FloatTensor([float(has_image)]),
            'img_path': img_path if has_image else ''
        }
    
    @staticmethod
    def get_default_transform():
        return transforms.Compose([
            transforms.Resize((Config.image_size, Config.image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

# ==================== 训练流程 ====================
import numpy as np
from sklearn.metrics import roc_curve, roc_auc_score, accuracy_score, confusion_matrix
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

class Trainer:
    def __init__(self, model, device=None):
        """
        参数:
            model: 要训练的模型
            device: 训练设备 (默认使用Config.device)
        """
        self.model = model.to(device or Config.device)
        self.device = device or Config.device
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.AdamW(
            model.parameters(), 
            lr=Config.lr, 
            weight_decay=Config.weight_decay
        )
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, 
            mode='max', 
            factor=0.5, 
            patience=5, 
            verbose=True
        )
        self.scaler = torch.cuda.amp.GradScaler(enabled=self.device.type == 'cuda')
        
        # 训练状态跟踪
        self.best_youden = -np.inf
        self.best_auc = -np.inf
        self.best_threshold = 0.5
        self.epoch_metrics = {
            'train_loss': [],
            'val_youden': [],
            'val_auc': [],
            'val_acc': []
        }

    def calculate_metrics(self, y_true, y_prob, threshold=None):
        """
        计算评估指标，包括约登指数和最佳阈值
        
        参数:
            y_true: 真实标签
            y_prob: 预测概率 (二维数组，shape=[n_samples, n_classes])
            threshold: 自定义阈值 (None则自动计算最佳阈值)
        
        返回:
            metrics: 包含各项指标的字典
        """
        metrics = {}
        
        # 二分类任务处理
        if Config.num_classes == 2:
            y_prob = y_prob[:, 1] if y_prob.shape[1] == 2 else y_prob
            
            # 计算ROC曲线和最佳阈值
            fpr, tpr, thresholds = roc_curve(y_true, y_prob)
            youden = tpr - fpr  # = 敏感度 + 特异度 - 1
            best_idx = np.argmax(youden)
            
            # 确定使用的阈值
            metrics['threshold'] = threshold if threshold is not None else thresholds[best_idx]
            y_pred = (y_prob > metrics['threshold']).astype(int)
            
            # 计算指标
            metrics['youden'] = youden[best_idx]
            metrics['auc'] = roc_auc_score(y_true, y_prob)
            
            # 计算混淆矩阵指标
            tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
            metrics['accuracy'] = (tp + tn) / (tp + tn + fp + fn)
            metrics['sensitivity'] = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            metrics['specificity'] = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        
        # 多分类任务处理
        else:
            y_pred = np.argmax(y_prob, axis=1)
            metrics['auc'] = roc_auc_score(y_true, y_prob, multi_class='ovo', average='macro')
            metrics['accuracy'] = accuracy_score(y_true, y_pred)
            
            # 计算每个类的敏感性和特异性
            cm = confusion_matrix(y_true, y_pred)
            metrics['sensitivity'] = []
            metrics['specificity'] = []
            for i in range(Config.num_classes):
                tp = cm[i, i]
                fn = cm[i, :].sum() - tp
                fp = cm[:, i].sum() - tp
                tn = cm.sum() - tp - fn - fp
                metrics['sensitivity'].append(tp / (tp + fn) if (tp + fn) > 0 else 0.0)
                metrics['specificity'].append(tn / (tn + fp) if (tn + fp) > 0 else 0.0)
        
        return metrics

    def train_epoch(self, train_loader):
        """执行一个训练epoch"""
        self.model.train()
        total_loss = 0.0
        progress_bar = tqdm(train_loader, desc=f"Training", leave=False)
        
        for batch in progress_bar:
            # 数据加载
            tables = batch['table'].to(self.device)
            images = batch['image'].to(self.device)
            labels = batch['label'].to(self.device)
            has_image = batch['has_image'].bool().to(self.device)
            
            # 梯度清零
            self.optimizer.zero_grad()
            
            # 混合精度训练
            with torch.cuda.amp.autocast(enabled=self.device.type == 'cuda'):
                outputs = self.model(tables, images, has_image)
                loss = self.criterion(outputs, labels)
            
            # 反向传播
            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()
            
            # 记录损失
            total_loss += loss.item()
            progress_bar.set_postfix({'loss': f"{loss.item():.4f}"})
        
        return total_loss / len(train_loader)

    def evaluate(self, data_loader, threshold=None):
        """在验证集/测试集上评估模型"""
        self.model.eval()
        all_probs, all_labels = [], []
        
        with torch.no_grad():
            for batch in tqdm(data_loader, desc="Evaluating", leave=False):
                # 数据加载
                tables = batch['table'].to(self.device)
                images = batch['image'].to(self.device)
                labels = batch['label'].to(self.device)
                has_image = batch['has_image'].bool().to(self.device)
                
                # 前向传播
                outputs = self.model(tables, images, has_image)
                probs = torch.softmax(outputs, dim=1)
                
                # 收集结果
                all_probs.append(probs.cpu().numpy())
                all_labels.append(labels.cpu().numpy())
        
        # 合并所有batch的结果
        y_prob = np.concatenate(all_probs, axis=0)
        y_true = np.concatenate(all_labels, axis=0)
        
        # 计算指标
        metrics = self.calculate_metrics(y_true, y_prob, threshold)
        return metrics

    def train(self, train_loader, val_loader, test_loader=None):
        """完整的训练流程"""
        best_model_path = "best_youden_model.pth"
        
        for epoch in range(Config.epochs):
            print(f"\nEpoch {epoch+1}/{Config.epochs}")
            
            # 训练阶段
            train_loss = self.train_epoch(train_loader)
            self.epoch_metrics['train_loss'].append(train_loss)
            
            # 验证阶段
            val_metrics = self.evaluate(val_loader)
            self.epoch_metrics['val_youden'].append(val_metrics.get('youden', 0))
            self.epoch_metrics['val_auc'].append(val_metrics.get('auc', 0))
            self.epoch_metrics['val_acc'].append(val_metrics.get('accuracy', 0))
            
            # 打印指标
            print(f"Train Loss: {train_loss:.4f}")
            print(f"Val Youden: {val_metrics.get('youden', 0):.4f} | "
                  f"AUC: {val_metrics.get('auc', 0):.4f} | "
                  f"Acc: {val_metrics.get('accuracy', 0):.4f}"
                  f"Sen: {val_metrics.get('sensitivity', 0):.4f} |"
                  f"Spe: {val_metrics.get('specificity', 0):.4f}")
            
            # 保存最佳模型 (基于约登指数)
            if val_metrics.get('youden', 0) > self.best_youden:
                self.best_youden = val_metrics['youden']
                self.best_auc = val_metrics['auc']
                self.best_threshold = val_metrics.get('threshold', 0.5)
                
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'best_youden': self.best_youden,
                    'best_auc': self.best_auc,
                    'threshold': self.best_threshold,
                    'metrics': val_metrics
                }, best_model_path)
                print(f"🚀 New best model saved (Youden: {self.best_youden:.4f})")
            
            # 学习率调整
            self.scheduler.step(val_metrics.get('youden', 0))
        
        # 最终测试评估
        if test_loader is not None:
            print("\nFinal Testing with Best Model...")
            checkpoint = torch.load(best_model_path)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            test_metrics = self.evaluate(test_loader, checkpoint['threshold'])
            
            print(f"Test Youden: {test_metrics.get('youden', 0):.4f} | "
                  f"AUC: {test_metrics.get('auc', 0):.4f} | "
                  f"Acc: {test_metrics.get('accuracy', 0):.4f} |"
                  f"Sen: {test_metrics.get('sensitivity', 0):.4f} |"
                  f"Spe: {test_metrics.get('specificity', 0):.4f}"
                  )
            
            return test_metrics

# ==================== 主程序 ====================
def load_data():
    train_df = pd.read_excel(Config.train_table_path)
    train_table_data = train_df.drop(['index', 'IVIG抵抗1是0否'], axis=1)
    train_indices = train_df['index'].values
    train_labels = train_df['IVIG抵抗1是0否'].values
    
    test_df = pd.read_excel(Config.test_table_path)
    test_table_data = test_df.drop(['index', 'IVIG抵抗1是0否'], axis=1)
    test_indices = test_df['index'].values
    test_labels = test_df['IVIG抵抗1是0否'].values
    
    Config.table_dim = train_table_data.shape[1]
    Config.num_classes = len(np.unique(train_labels))
    
    train_dataset = MultimodalDataset(
        train_table_data,
        train_indices,
        train_labels,
        image_dir=Config.train_image_dir,
        transform=transforms.Compose([
            transforms.Resize((Config.image_size, Config.image_size)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ]))
    
    test_dataset = MultimodalDataset(
        test_table_data,
        test_indices,
        test_labels,
        image_dir=Config.test_image_dir
    )
    
    full_table_dataset = MultimodalDataset(
        train_table_data,
        train_indices,
        train_labels,
        image_dir=Config.train_image_dir
    )
    
    return (
        DataLoader(train_dataset, batch_size=Config.batch_size, shuffle=True, num_workers=4),
        DataLoader(test_dataset, batch_size=Config.batch_size, num_workers=4),
        DataLoader(full_table_dataset, batch_size=Config.batch_size, num_workers=4)
    )

def pretrain_table_encoder(model, loader):
    params = list(model.table_encoder.parameters()) + list(model.classifier.parameters())
    optimizer = optim.AdamW(params, lr=Config.lr)
    criterion = nn.CrossEntropyLoss()
    
    for epoch in range(10):  # 预训练10轮
        model.train()
        total_loss = 0
        correct = 0
        
        for batch in loader:
            tables = batch['table'].to(Config.device)
            labels = batch['label'].to(Config.device)
            
            dummy_images = torch.zeros(len(tables), 3, Config.image_size, Config.image_size).to(Config.device)
            has_image = torch.zeros(len(tables), dtype=torch.bool).to(Config.device)
            
            optimizer.zero_grad()
            outputs = model(tables, dummy_images, has_image)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            correct += (predicted == labels).sum().item()
        
        print(f"Pretrain Epoch {epoch+1}/10: Loss: {total_loss/len(loader):.4f} | Acc: {correct/len(loader.dataset)*100:.2f}%")

def train_model():
    train_loader, val_loader, full_table_loader = load_data()
    model = MultimodalTransformer()
    trainer = Trainer(model)
    
    print("=== 预训练表格编码器 ===")
    pretrain_table_encoder(model, full_table_loader)
    
    print("\n=== 训练多模态模型 ===")
    trainer.train(train_loader, val_loader)

if __name__ == "__main__":
    train_model()