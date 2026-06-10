import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.models as models
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import numpy as np
import os
from PIL import Image
from sklearn.model_selection import train_test_split
import pandas as pd
from sklearn.metrics import roc_auc_score, accuracy_score, confusion_matrix
from collections import defaultdict
import logging

# ==================== 配置参数 ====================
class Config:
    # 数据参数
    table_dim = 50
    num_classes = 2
    image_size = 224
    
    # 路径配置
    train_image_dir = 'data/train'
    test_image_dir = 'data/test'
    train_table_path = 'data/muti_train_sds3.xlsx'
    test_table_path = 'data/muti_test.xlsx'
    image_ext = '.png'
    
    # 模型参数
    dim = 256
    dropout = 0.1
    
    # 训练参数
    batch_size = 32
    epochs = 100
    lr = 3e-5
    weight_decay = 1e-6
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 新增参数
    early_stopping_patience = 10
    num_workers = 4 if torch.cuda.is_available() else 2
    use_amp = True  # 自动混合精度

# ==================== 日志设置 ====================
def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('training.log'),
            logging.StreamHandler()
        ]
    )

# ==================== 数据加载 ====================
class MultimodalDataset(Dataset):
    def __init__(self, table_data, indices, labels, image_dir, transform=None):
        """
        参数:
            table_data: DataFrame或numpy数组
            indices: 索引列表/数组
            labels: 标签列表/数组
            image_dir: 图片目录路径
            transform: 图像变换
        """
        # 确保输入是numpy数组
        self.table_data = table_data.values if isinstance(table_data, pd.DataFrame) else table_data
        self.indices = np.array(indices)
        self.labels = np.array(labels)
        self.image_dir = image_dir
        self.transform = transform or self.get_default_transform()
        
        # 计算表格数据的均值和标准差
        self.table_mean = torch.FloatTensor(self.table_data.mean(axis=0))
        self.table_std = torch.FloatTensor(self.table_data.std(axis=0) + 1e-6)
    
    def __len__(self):
        return len(self.labels)
    
    def __getitem__(self, idx):
        # 处理表格数据
        table = (torch.FloatTensor(self.table_data[idx]) - self.table_mean) / self.table_std
        label = torch.LongTensor([self.labels[idx]]).squeeze()
        
        # 处理图像数据
        img_path = os.path.join(self.image_dir, f"{self.indices[idx]}{Config.image_ext}")
        has_image = os.path.exists(img_path)
        
        if has_image:
            image = Image.open(img_path).convert('RGB')
            image = self.transform(image)
        else:
            image = torch.zeros(3, Config.image_size, Config.image_size)
        
        return {
            'table': table,
            'image': image,
            'label': label,
            'has_image': torch.tensor([float(has_image)]),
            'img_path': img_path if has_image else ''
        }
    
    @staticmethod
    def get_default_transform():
        return transforms.Compose([
            transforms.Resize((Config.image_size, Config.image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

# ==================== 修复的模型定义 ====================
class CrossAttentionFusion(nn.Module):
    """中期融合的交叉注意力层"""
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.table_to_image = nn.MultiheadAttention(dim, num_heads=4, batch_first=True)
        self.image_to_table = nn.MultiheadAttention(dim, num_heads=4, batch_first=True)
        
    def forward(self, table_feat, img_feat):
        # 表格作为query，图像作为key/value
        table_out, _ = self.table_to_image(table_feat, img_feat, img_feat)
        # 图像作为query，表格作为key/value
        img_out, _ = self.image_to_table(img_feat, table_feat, table_feat)
        return torch.cat([table_out, img_out], dim=-1)

class FixedMultimodalModel(nn.Module):
    def __init__(self, table_dim, num_classes):
        super().__init__()
        
        # 表格编码器
        self.table_encoder = nn.Sequential(
            nn.Linear(table_dim, 256),
            nn.ReLU(),
            nn.Dropout(Config.dropout),
            nn.Linear(256, Config.dim),
            nn.LayerNorm(Config.dim)
        )
        
        # 图像编码器 (使用预训练ResNet18)
        self.img_encoder = models.resnet18(pretrained=True)
        self.img_encoder.fc = nn.Linear(self.img_encoder.fc.in_features, Config.dim)
        
        # 模态缺失嵌入
        self.missing_img_embed = nn.Parameter(torch.randn(1, Config.dim))
        
        # 中期融合层
        self.fusion = CrossAttentionFusion(dim=Config.dim)
        
        # 分类头
        self.classifier = nn.Sequential(
            nn.Linear(Config.dim*2, Config.dim),
            nn.ReLU(),
            nn.Dropout(Config.dropout),
            nn.Linear(Config.dim, num_classes)
        )
    
    def forward(self, table_data, img_data, has_image=None):
        # 编码表格数据
        table_feat = self.table_encoder(table_data)
        table_feat = table_feat.unsqueeze(1)  # [batch, 1, dim]
        
        # 处理图像数据 - 修复数据类型问题
        if has_image is None:
            # 默认模式，假设所有样本都有图像
            img_feat = self.img_encoder(img_data)
        else:
            # 确保has_image是一维布尔张量
            has_image = has_image.squeeze(-1).bool()
            
            # 初始化所有样本为missing embedding
            img_feat = self.missing_img_embed.expand(table_data.size(0), -1)
            
            # 对有图像的样本进行编码
            if has_image.any():
                # 获取有图像的样本
                valid_images = img_data[has_image]
                # 编码这些图像
                valid_img_feat = self.img_encoder(valid_images)
                
                # 修复：确保数据类型匹配
                # 方法1：将valid_img_feat转换为与img_feat相同的数据类型
                valid_img_feat = valid_img_feat.to(img_feat.dtype)
                
                # 创建一个全特征张量，然后填充有效特征
                full_img_feat = img_feat.clone()
                full_img_feat[has_image] = valid_img_feat
                img_feat = full_img_feat
        
        img_feat = img_feat.unsqueeze(1)  # [batch, 1, dim]
        
        # 中期融合
        fused = self.fusion(table_feat, img_feat)
        
        # 分类预测
        return self.classifier(fused.squeeze(1))

# ==================== 修复的训练流程 ====================
class FixedTrainer:
    def __init__(self, model):
        self.model = model.to(Config.device)
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.AdamW(model.parameters(), lr=Config.lr, weight_decay=Config.weight_decay)
        self.scaler = torch.cuda.amp.GradScaler(enabled=Config.device.type == 'cuda' and Config.use_amp)
        self.best_auc = 0
        self.patience_counter = 0
        
    def calculate_metrics(self, y_true, y_pred, y_prob):
        """计算各类评估指标"""
        metrics = {}
        
        # 确保输入为numpy数组
        y_true = np.array(y_true)
        y_pred = np.array(y_pred)
        y_prob = np.array(y_prob)
        
        # 计算AUC
        try:
            if Config.num_classes > 2:
                metrics['auc'] = roc_auc_score(y_true, y_prob, multi_class='ovo', average='macro')
            else:
                metrics['auc'] = roc_auc_score(y_true, y_prob[:, 1])
        except Exception as e:
            print(f"计算AUC时出错: {e}")
            metrics['auc'] = 0.0
        
        # 计算准确率
        metrics['accuracy'] = accuracy_score(y_true, y_pred)
        
        # 计算混淆矩阵
        cm = confusion_matrix(y_true, y_pred)
        
        # 二分类和多分类分别处理
        if Config.num_classes == 2:
            tn, fp, fn, tp = cm.ravel()
            metrics['sensitivity'] = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            metrics['specificity'] = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        else:
            # 多分类计算每个类的指标
            sensitivity = []
            specificity = []
            for i in range(Config.num_classes):
                tp = cm[i, i]
                fn = cm[i, :].sum() - tp
                fp = cm[:, i].sum() - tp
                tn = cm.sum() - tp - fn - fp
                
                sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
                spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
                sensitivity.append(sens)
                specificity.append(spec)
            
            metrics['sensitivity'] = sensitivity
            metrics['specificity'] = specificity
        
        return metrics
    
    def evaluate(self, loader):
        self.model.eval()
        all_preds = []
        all_probs = []
        all_labels = []
        
        with torch.no_grad():
            for batch in loader:
                tables = batch['table'].to(Config.device)
                images = batch['image'].to(Config.device)
                labels = batch['label'].to(Config.device)
                has_image = batch['has_image'].bool().to(Config.device)
                
                # 在评估时不使用混合精度
                outputs = self.model(tables, images, has_image)
                probs = torch.softmax(outputs, dim=1)
                
                _, preds = torch.max(outputs, 1)
                
                all_preds.extend(preds.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        return self.calculate_metrics(all_labels, all_preds, all_probs)
    
    def train_epoch(self, loader):
        self.model.train()
        total_loss = 0
        
        for batch in loader:
            tables = batch['table'].to(Config.device)
            images = batch['image'].to(Config.device)
            labels = batch['label'].to(Config.device)
            has_image = batch['has_image'].to(Config.device).bool()
            
            self.optimizer.zero_grad()
            
            # 使用混合精度训练
            with torch.cuda.amp.autocast(enabled=Config.device.type == 'cuda' and Config.use_amp):
                outputs = self.model(tables, images, has_image)
                loss = self.criterion(outputs, labels)
            
            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()
            
            total_loss += loss.item()
        
        return total_loss / len(loader)
    
    def print_metrics(self, metrics):
        """格式化打印评估指标"""
        print(f"\n{'='*30}")
        print(f"AUC: {metrics['auc']:.4f}")
        print(f"Accuracy: {metrics['accuracy']:.4f}")
        
        if Config.num_classes == 2:
            print(f"Sensitivity: {metrics['sensitivity']:.4f}")
            print(f"Specificity: {metrics['specificity']:.4f}")
        else:
            print("\nClass-wise Metrics:")
            print(f"{'Class':<10}{'Sensitivity':<15}{'Specificity':<15}")
            for i in range(Config.num_classes):
                print(f"{i:<10}{metrics['sensitivity'][i]:<15.4f}{metrics['specificity'][i]:<15.4f}")
        print('='*30)

    def train(self, train_loader, val_loader):
        best_auc = 0
        for epoch in range(Config.epochs):
            # 训练阶段
            train_loss = self.train_epoch(train_loader)
            
            # 评估阶段
            val_metrics = self.evaluate(val_loader)
            
            # 打印结果
            print(f"\nEpoch {epoch+1}/{Config.epochs} - Train Loss: {train_loss:.4f}")
            self.print_metrics(val_metrics)
            
            # 保存最佳模型
            if val_metrics['auc'] > best_auc:
                best_auc = val_metrics['auc']
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'best_auc': best_auc,
                    'metrics': val_metrics
                }, 'best_multimodal_model.pth')
                print(f"🚀 New best model saved with AUC: {best_auc:.4f}")
                self.patience_counter = 0
            else:
                self.patience_counter += 1
                
            # 早停检查
            if self.patience_counter >= Config.early_stopping_patience:
                print(f"Early stopping at epoch {epoch+1}")
                break

# ==================== 数据准备 ====================
def load_data():
    # 加载训练集
    train_df = pd.read_excel(Config.train_table_path)
    train_table_data = train_df.drop(['index', 'IVIG抵抗1是0否'], axis=1)  # 替换为实际的标签列名
    train_indices = train_df['index'].values
    train_labels = train_df['IVIG抵抗1是0否'].values
    
    # 加载测试集
    test_df = pd.read_excel(Config.test_table_path)
    test_table_data = test_df.drop(['index', 'IVIG抵抗1是0否'], axis=1)  # 替换为实际的标签列名
    test_indices = test_df['index'].values
    test_labels = test_df['IVIG抵抗1是0否'].values
    
    # 更新配置
    Config.table_dim = train_table_data.shape[1]
    Config.num_classes = len(np.unique(train_labels))
    
    # 创建数据集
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
        ])
    )
    
    test_dataset = MultimodalDataset(
        test_table_data,
        test_indices,
        test_labels,
        image_dir=Config.test_image_dir
    )
    
    # 创建纯表格数据集 (仅使用训练集)
    full_table_dataset = MultimodalDataset(
        train_table_data,
        train_indices,
        train_labels,
        image_dir=Config.train_image_dir
    )
    
    return (
        DataLoader(train_dataset, batch_size=Config.batch_size, shuffle=True, num_workers=Config.num_workers),
        DataLoader(test_dataset, batch_size=Config.batch_size, num_workers=Config.num_workers),
        DataLoader(full_table_dataset, batch_size=Config.batch_size, num_workers=Config.num_workers)
    )

# ==================== 两阶段训练 ====================
def pretrain_table_encoder(model, loader):
    """使用所有样本预训练表格编码器"""
    # 只训练表格相关部分
    params = list(model.table_encoder.parameters()) + list(model.classifier.parameters())
    optimizer = optim.AdamW(params, lr=Config.lr)
    criterion = nn.CrossEntropyLoss()
    
    for epoch in range(Config.epochs // 2):
        model.train()
        total_loss = 0
        correct = 0
        
        for batch in loader:
            tables = batch['table'].to(Config.device)
            labels = batch['label'].to(Config.device)
            
            # 使用零图像和缺失标志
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
        
        print(f"Pretrain Epoch {epoch+1}/{Config.epochs//2}: "
              f"Loss: {total_loss/len(loader):.4f} | "
              f"Acc: {correct/len(loader.dataset)*100:.2f}%")

def train_model():
    # 加载数据
    train_loader, val_loader, full_table_loader = load_data()
    
    # 初始化模型
    model = FixedMultimodalModel(Config.table_dim, Config.num_classes)
    trainer = FixedTrainer(model)
    
    # 阶段1: 预训练表格编码器 (使用全部样本)
    print("=== 预训练表格编码器 ===")
    pretrain_table_encoder(model, full_table_loader)
    
    # 阶段2: 训练完整多模态模型 (使用有图像样本)
    print("\n=== 训练多模态模型 ===")
    trainer.train(train_loader, val_loader)

# ==================== 推理接口 ====================
class MultimodalPredictor:
    def __init__(self, model_path=None):
        self.model = FixedMultimodalModel(Config.table_dim, Config.num_classes).to(Config.device)
        self.transform = MultimodalDataset.get_default_transform()
        
        if model_path and os.path.exists(model_path):
            checkpoint = torch.load(model_path, map_location=Config.device)
            self.model.load_state_dict(checkpoint['model_state_dict'])
        
        # 获取表格统计量
        _, _, full_loader = load_data()
        full_dataset = full_loader.dataset
        self.table_mean = full_dataset.table_mean.to(Config.device)
        self.table_std = full_dataset.table_std.to(Config.device)
        
        self.model.eval()
    
    def predict(self, table_data, image_path=None):
        """预测方法
        
        参数:
            table_data: 表格数据，形状为[table_dim]的numpy数组
            image_path: 可选，图像路径
            
        返回:
            类别概率的numpy数组，形状为[num_classes]
        """
        # 预处理表格数据
        table_tensor = (torch.FloatTensor(table_data).to(Config.device) - self.table_mean) / self.table_std
        
        # 处理图像数据
        if image_path and os.path.exists(image_path):
            try:
                image = Image.open(image_path).convert('RGB')
                image_tensor = self.transform(image).unsqueeze(0).to(Config.device)
                has_image = torch.ones(1, dtype=torch.bool).to(Config.device)
            except Exception as e:
                print(f"Error loading image: {e}")
                image_tensor = torch.zeros(1, 3, Config.image_size, Config.image_size).to(Config.device)
                has_image = torch.zeros(1, dtype=torch.bool).to(Config.device)
        else:
            image_tensor = torch.zeros(1, 3, Config.image_size, Config.image_size).to(Config.device)
            has_image = torch.zeros(1, dtype=torch.bool).to(Config.device)
        
        # 推理
        with torch.no_grad():
            output = self.model(table_tensor.unsqueeze(0), image_tensor, has_image)
            probs = torch.softmax(output, dim=1)
        
        return probs.cpu().numpy().squeeze()

# ==================== 主程序 ====================
if __name__ == "__main__":
    # 训练模型
    train_model()
    
    # 示例推理
    predictor = MultimodalPredictor('best_multimodal_model.pth')
    
    # 模拟数据
    sample_table = np.random.randn(Config.table_dim)
    sample_image_path = None  # 或实际图片路径
    
    # 预测
    probabilities = predictor.predict(sample_table, sample_image_path)
    print(f"Predicted probabilities: {probabilities}")
    print(f"Predicted class: {np.argmax(probabilities)}")