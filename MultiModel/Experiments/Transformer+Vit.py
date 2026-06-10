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
from collections import defaultdict
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

# ==================== 配置参数 ====================
class Config:
    # 数据参数
    table_dim = 50  # 根据实际数据调整
    num_classes = 2  # 根据实际数据调整
    image_size = 224
    
    # 路径配置 - 使用正斜杠避免转义问题
    train_image_dir = 'data/train'  # 训练集图片目录
    test_image_dir = 'data/test'    # 测试集图片目录
    train_table_path = 'data/muti_train_sds2.xlsx'  # 训练集表格路径
    test_table_path = 'data/muti_test.xlsx'    # 测试集表格路径
    image_ext = '.png'  # 图片扩展名
    
    # Transformer参数
    dim = 256  # 统一特征维度
    table_depth = 4  # 表格Transformer层数
    fusion_depth = 2  # 融合层数
    heads = 8  # 注意力头数
    mlp_ratio = 4  # MLP扩展比例
    dropout = 0.1
    
    # 训练参数
    batch_size = 32
    epochs = 50  # 减少轮次以便快速测试
    lr = 3e-5
    weight_decay = 1e-6
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    def __init__(self):
        print(f"使用设备: {self.device}")

# ==================== 数据加载 ====================
class MultimodalDataset(Dataset):
    def __init__(self, table_data, indices, labels, image_dir, transform=None, is_train=True):
        """
        参数:
            table_data: DataFrame或numpy数组
            indices: 索引列表/数组
            labels: 标签列表/数组
            image_dir: 图片目录路径
            transform: 图像变换
            is_train: 是否为训练模式
        """
        # 确保输入是numpy数组
        self.table_data = table_data.values if isinstance(table_data, pd.DataFrame) else table_data
        self.indices = np.array(indices)
        self.labels = np.array(labels)
        self.image_dir = image_dir
        self.transform = transform or self.get_default_transform(is_train)
        self.is_train = is_train
        
        # 计算表格数据的均值和标准差
        self.table_mean = torch.FloatTensor(self.table_data.mean(axis=0))
        self.table_std = torch.FloatTensor(self.table_data.std(axis=0) + 1e-6)
        
        # 更新配置中的表格维度
        Config.table_dim = self.table_data.shape[1]
        print(f"检测到表格维度: {Config.table_dim}")
        
        # 统计图像存在情况
        self.available_images = self._check_image_availability()
        print(f"数据集加载完成: 总样本 {len(self.labels)}, 有图像样本 {sum(self.available_images)}")
    
    def _check_image_availability(self):
        """检查图像文件是否存在"""
        available = []
        for idx in range(len(self.indices)):
            img_path = os.path.join(self.image_dir, f"{self.indices[idx]}{Config.image_ext}")
            available.append(os.path.exists(img_path))
        return available
    
    def __len__(self):
        return len(self.labels)
    
    def __getitem__(self, idx):
        # 处理表格数据
        table = (torch.FloatTensor(self.table_data[idx]) - self.table_mean) / self.table_std
        label = torch.LongTensor([self.labels[idx]]).squeeze()
        
        # 处理图像数据
        img_path = os.path.join(self.image_dir, f"{self.indices[idx]}{Config.image_ext}")
        has_image = self.available_images[idx]
        
        if has_image:
            try:
                image = Image.open(img_path).convert('RGB')
                image = self.transform(image)
            except Exception as e:
                print(f"加载图像失败 {img_path}: {e}")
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
    def get_default_transform(is_train=True):
        if is_train:
            return transforms.Compose([
                transforms.Resize((Config.image_size, Config.image_size)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=15),
                transforms.ColorJitter(brightness=0.2, contrast=0.2),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
        else:
            return transforms.Compose([
                transforms.Resize((Config.image_size, Config.image_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])

# ==================== 模型架构 ====================
class TableTransformer(nn.Module):
    """处理表格数据的Transformer编码器"""
    def __init__(self, input_dim):
        super().__init__()
        self.input_dim = input_dim
        print(f"表格编码器输入维度: {input_dim}")
        
        self.input_proj = nn.Linear(input_dim, Config.dim)
        self.cls_token = nn.Parameter(torch.randn(1, 1, Config.dim))
        self.pos_embed = nn.Parameter(torch.randn(1, 2, Config.dim))  # CLS + 表格token
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=Config.dim,
            nhead=Config.heads,
            dim_feedforward=Config.dim * Config.mlp_ratio,
            dropout=Config.dropout,
            activation='gelu',
            batch_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=Config.table_depth)
        
        # 初始化参数
        self._init_weights()
    
    def _init_weights(self):
        nn.init.xavier_uniform_(self.input_proj.weight)
        nn.init.zeros_(self.input_proj.bias)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
    
    def forward(self, x):
        # x: [batch, table_dim]
        batch_size = x.shape[0]
        
        # 检查输入维度
        if x.shape[1] != self.input_dim:
            raise ValueError(f"输入维度不匹配: 期望 {self.input_dim}, 实际 {x.shape[1]}")
        
        x = self.input_proj(x).unsqueeze(1)  # [batch, 1, dim]
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)  # [batch, 2, dim]
        x = x + self.pos_embed
        x = self.encoder(x)
        return x[:, 0]  # 返回CLS token

class MultimodalTransformer(nn.Module):
    """处理缺失模态的多模态Transformer"""
    def __init__(self, table_dim):
        super().__init__()
        
        print(f"初始化多模态Transformer，表格维度: {table_dim}")
        
        # 表格编码器
        self.table_encoder = TableTransformer(table_dim)
        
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
        
        # 跨模态融合
        self.fusion_transformer = nn.TransformerEncoder(
            encoder_layer=nn.TransformerEncoderLayer(
                d_model=Config.dim,
                nhead=Config.heads,
                dim_feedforward=Config.dim * Config.mlp_ratio,
                dropout=Config.dropout,
                activation='gelu',
                batch_first=True
            ),
            num_layers=Config.fusion_depth
        )
        
        # 分类头
        self.classifier = nn.Sequential(
            nn.LayerNorm(Config.dim),
            nn.Linear(Config.dim, Config.dim // 2),
            nn.GELU(),
            nn.Dropout(Config.dropout),
            nn.Linear(Config.dim // 2, Config.num_classes)
        )
        
        self._init_weights()
    
    def _init_weights(self):
        # 初始化缺失嵌入
        for param in self.missing_emb.values():
            nn.init.trunc_normal_(param, std=0.02)
    
    def forward(self, table, image, has_image=None):
        batch_size = table.size(0)
        
        # 检查表格数据维度
        if table.shape[1] != self.table_encoder.input_dim:
            raise ValueError(f"表格数据维度不匹配: 期望 {self.table_encoder.input_dim}, 实际 {table.shape[1]}")
        
        # 处理表格特征
        table_feat = self.table_encoder(table)
        
        # 处理图像特征
        if has_image is None:
            # 默认模式，假设图像存在
            img_feat = self.img_encoder(image)
        else:
            # 根据has_image标志处理
            img_feat = torch.zeros(batch_size, Config.dim, device=table.device)
            if has_image.any():
                valid_indices = has_image.nonzero(as_tuple=True)[0]
                if len(valid_indices) > 0:
                    img_feat[valid_indices] = self.img_encoder(image[valid_indices])
            
            # 为缺失图像添加特殊嵌入
            if not has_image.all():
                missing_indices = (~has_image).nonzero(as_tuple=True)[0]
                if len(missing_indices) > 0:
                    img_feat[missing_indices] = self.missing_emb['image'].expand(len(missing_indices), -1)
        
        # 特征融合
        fused = torch.stack([table_feat, img_feat], dim=1)  # [batch, 2, dim]
        fused = self.fusion_transformer(fused)
        fused = fused.mean(dim=1)  # 平均 pooling
        
        # 分类
        return self.classifier(fused)

# ==================== 训练流程 ====================
class Trainer:
    def __init__(self, model):
        self.model = model.to(Config.device)
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.AdamW(model.parameters(), lr=Config.lr, weight_decay=Config.weight_decay)
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=Config.epochs)
        self.scaler = torch.cuda.amp.GradScaler(enabled=Config.device.type == 'cuda')
        
        print(f"训练器初始化完成，参数数量: {sum(p.numel() for p in model.parameters()):,}")
    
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
                # 二分类时确保y_prob形状正确
                if y_prob.ndim > 1 and y_prob.shape[1] == 2:
                    metrics['auc'] = roc_auc_score(y_true, y_prob[:, 1])
                else:
                    metrics['auc'] = roc_auc_score(y_true, y_prob)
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
            metrics['precision'] = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            metrics['f1'] = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
            
            # 保存混淆矩阵详细数据
            metrics['confusion_matrix'] = {
                'tn': tn, 'fp': fp, 'fn': fn, 'tp': tp
            }
        else:
            # 多分类计算每个类的指标
            sensitivity = []
            specificity = []
            precision = []
            f1_scores = []
            
            for i in range(Config.num_classes):
                tp = cm[i, i]
                fn = cm[i, :].sum() - tp
                fp = cm[:, i].sum() - tp
                tn = cm.sum() - tp - fn - fp
                
                sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
                spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
                prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
                f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
                
                sensitivity.append(sens)
                specificity.append(spec)
                precision.append(prec)
                f1_scores.append(f1)
            
            metrics['sensitivity'] = sensitivity
            metrics['specificity'] = specificity
            metrics['precision'] = precision
            metrics['f1'] = f1_scores
        
        # 只转换数值类型的指标，跳过字典类型的指标
        for k, v in metrics.items():
            if isinstance(v, (list, np.ndarray)):
                metrics[k] = [float(x) for x in v]
            elif isinstance(v, (int, float, np.number)):
                metrics[k] = float(v)
            # 对于字典类型，我们保持原样
        
        return metrics
    
    def evaluate(self, loader, phase="测试集"):
        """评估模型性能"""
        self.model.eval()
        all_preds = []
        all_probs = []
        all_labels = []
        all_has_image = []
        
        with torch.no_grad():
            for batch in loader:
                tables = batch['table'].to(Config.device)
                images = batch['image'].to(Config.device)
                labels = batch['label'].to(Config.device)
                has_image = batch['has_image'].bool().to(Config.device)
                
                outputs = self.model(tables, images, has_image)
                probs = torch.softmax(outputs, dim=1)
                
                _, preds = torch.max(outputs, 1)
                
                all_preds.extend(preds.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_has_image.extend(has_image.cpu().numpy())
        
        # 转换为numpy数组
        y_true = np.array(all_labels)
        y_pred = np.array(all_preds)
        y_prob = np.array(all_probs)
        has_image_arr = np.array(all_has_image)
        
        # 确保has_image_arr是一维数组
        if has_image_arr.ndim > 1:
            has_image_arr = has_image_arr.flatten()
        
        # 整体评估
        metrics = self.calculate_metrics(y_true, y_pred, y_prob)
        
        # 分别评估有图像和无图像的情况
        if has_image_arr.any():
            # 确保索引正确
            has_image_indices = has_image_arr.astype(bool)
            if len(y_true) == len(has_image_indices):
                metrics_with_image = self.calculate_metrics(
                    y_true[has_image_indices], 
                    y_pred[has_image_indices], 
                    y_prob[has_image_indices]
                )
                metrics['with_image'] = metrics_with_image
        
        if not has_image_arr.all():
            # 确保索引正确
            no_image_indices = ~has_image_arr.astype(bool)
            if len(y_true) == len(no_image_indices):
                metrics_without_image = self.calculate_metrics(
                    y_true[no_image_indices], 
                    y_pred[no_image_indices], 
                    y_prob[no_image_indices]
                )
                metrics['without_image'] = metrics_without_image
        
        return metrics, y_true, y_pred, y_prob
    
    def train_epoch(self, loader):
        """训练一个epoch"""
        self.model.train()
        total_loss = 0
        correct = 0
        total = 0
        
        for batch_idx, batch in enumerate(loader):
            tables = batch['table'].to(Config.device)
            images = batch['image'].to(Config.device)
            labels = batch['label'].to(Config.device)
            has_image = batch['has_image'].bool().to(Config.device)
            
            self.optimizer.zero_grad()
            
            # 检查表格数据维度
            if tables.shape[1] != Config.table_dim:
                print(f"警告: 表格数据维度不匹配，期望 {Config.table_dim}，实际 {tables.shape[1]}")
                continue
            
            with torch.cuda.amp.autocast(enabled=Config.device.type == 'cuda'):
                outputs = self.model(tables, images, has_image)
                loss = self.criterion(outputs, labels)
            
            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()
            
            total_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            if batch_idx % 10 == 0:
                print(f'  Batch {batch_idx}/{len(loader)}, Loss: {loss.item():.4f}')
        
        accuracy = correct / total
        return total_loss / len(loader), accuracy
    
    def print_metrics(self, metrics, phase="测试集"):
        """格式化打印评估指标"""
        print(f"\n{'='*60}")
        print(f"{phase}评估结果:")
        print(f"{'='*60}")
        print(f"AUC:          {metrics['auc']:.4f}")
        print(f"Accuracy:     {metrics['accuracy']:.4f}")
        
        if Config.num_classes == 2:
            print(f"Sensitivity:  {metrics['sensitivity']:.4f}")
            print(f"Specificity:  {metrics['specificity']:.4f}")
            print(f"Precision:    {metrics['precision']:.4f}")
            print(f"F1-Score:     {metrics['f1']:.4f}")
            
            # 打印混淆矩阵
            if 'confusion_matrix' in metrics:
                cm = metrics['confusion_matrix']
                print(f"混淆矩阵:     TN={cm['tn']}, FP={cm['fp']}, FN={cm['fn']}, TP={cm['tp']}")
        else:
            print("\nClass-wise Metrics:")
            print(f"{'Class':<10}{'Sensitivity':<12}{'Specificity':<12}{'Precision':<12}{'F1-Score':<12}")
            for i in range(Config.num_classes):
                print(f"{i:<10}{metrics['sensitivity'][i]:<12.4f}{metrics['specificity'][i]:<12.4f}"
                      f"{metrics['precision'][i]:<12.4f}{metrics['f1'][i]:<12.4f}")
        
        # 打印有图像和无图像的对比
        if 'with_image' in metrics:
            print(f"\n有图像样本:")
            print(f"  AUC: {metrics['with_image']['auc']:.4f}, Accuracy: {metrics['with_image']['accuracy']:.4f}")
        
        if 'without_image' in metrics:
            print(f"无图像样本:")
            print(f"  AUC: {metrics['without_image']['auc']:.4f}, Accuracy: {metrics['without_image']['accuracy']:.4f}")
        
        print('='*60)

    def print_comparison(self, train_metrics, test_metrics):
        """打印训练集和测试集的对比结果"""
        print(f"\n{'='*80}")
        print("训练集 vs 测试集 性能对比")
        print(f"{'='*80}")
        print(f"{'指标':<15}{'训练集':<15}{'测试集':<15}{'差异':<15}")
        print(f"{'-'*80}")
        
        metrics_names = ['AUC', '准确率', '敏感性', '特异性', '精确率', 'F1-Score']
        train_values = [
            train_metrics['auc'],
            train_metrics['accuracy'],
            train_metrics['sensitivity'],
            train_metrics['specificity'],
            train_metrics['precision'],
            train_metrics['f1']
        ]
        test_values = [
            test_metrics['auc'],
            test_metrics['accuracy'],
            test_metrics['sensitivity'],
            test_metrics['specificity'],
            test_metrics['precision'],
            test_metrics['f1']
        ]
        
        for name, train_val, test_val in zip(metrics_names, train_values, test_values):
            diff = test_val - train_val
            diff_str = f"{diff:+.4f}"
            print(f"{name:<15}{train_val:<15.4f}{test_val:<15.4f}{diff_str:<15}")
        
        print(f"{'='*80}")

    def train(self, train_loader, test_loader):
        """完整的训练流程"""
        best_auc = 0
        train_losses = []
        train_metrics_history = []
        test_metrics_history = []
        
        print("开始训练...")
        for epoch in range(Config.epochs):
            print(f"\nEpoch {epoch+1}/{Config.epochs}")
            print("-" * 60)
            
            # 训练阶段
            train_loss, train_acc = self.train_epoch(train_loader)
            train_losses.append(train_loss)
            
            # 评估训练集和测试集
            train_metrics, _, _, _ = self.evaluate(train_loader, "训练集")
            test_metrics, _, _, _ = self.evaluate(test_loader, "测试集")
            
            # 只保存主要的数值指标用于历史记录
            train_main_metrics = {
                'auc': train_metrics['auc'],
                'accuracy': train_metrics['accuracy'],
                'sensitivity': train_metrics['sensitivity'],
                'specificity': train_metrics['specificity'],
                'precision': train_metrics['precision'],
                'f1': train_metrics['f1']
            }
            test_main_metrics = {
                'auc': test_metrics['auc'],
                'accuracy': test_metrics['accuracy'],
                'sensitivity': test_metrics['sensitivity'],
                'specificity': test_metrics['specificity'],
                'precision': test_metrics['precision'],
                'f1': test_metrics['f1']
            }
            
            train_metrics_history.append(train_main_metrics)
            test_metrics_history.append(test_main_metrics)
            
            # 打印结果
            print(f"训练损失: {train_loss:.4f}, 训练准确率: {train_acc:.4f}")
            self.print_metrics(train_metrics, "训练集")
            self.print_metrics(test_metrics, "测试集")
            
            # 打印对比结果
            self.print_comparison(train_main_metrics, test_main_metrics)
            
            # 保存最佳模型 (基于测试集AUC)
            current_test_auc = test_metrics['auc']
            if current_test_auc > best_auc:
                best_auc = current_test_auc
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'best_auc': best_auc,
                    'train_metrics': train_metrics,
                    'test_metrics': test_metrics,
                    'config': Config.__dict__
                }, 'best_model.pth')
                print(f"🚀 保存最佳模型! 测试集AUC: {best_auc:.4f}")
            
            self.scheduler.step()
        
        # 训练结束后打印最终总结
        self.print_final_summary(train_metrics_history, test_metrics_history)
        
        print(f"\n训练完成! 最佳测试集AUC: {best_auc:.4f}")

    def print_final_summary(self, train_metrics_history, test_metrics_history):
        """打印最终训练总结"""
        print(f"\n{'='*80}")
        print("最终训练总结")
        print(f"{'='*80}")
        
        # 找到最佳epoch
        best_epoch = np.argmax([metrics['auc'] for metrics in test_metrics_history])
        best_train_metrics = train_metrics_history[best_epoch]
        best_test_metrics = test_metrics_history[best_epoch]
        
        print(f"最佳轮次: {best_epoch + 1}")
        print(f"\n最佳模型性能:")
        self.print_comparison(best_train_metrics, best_test_metrics)
        
        # 打印训练过程指标变化
        print(f"\n训练过程指标变化:")
        print(f"{'轮次':<8}{'训练AUC':<12}{'测试AUC':<12}{'训练Acc':<12}{'测试Acc':<12}")
        print(f"{'-'*80}")
        for epoch in range(0, len(train_metrics_history), max(1, len(train_metrics_history)//10)):
            train_metrics = train_metrics_history[epoch]
            test_metrics = test_metrics_history[epoch]
            print(f"{epoch+1:<8}{train_metrics['auc']:<12.4f}{test_metrics['auc']:<12.4f}"
                  f"{train_metrics['accuracy']:<12.4f}{test_metrics['accuracy']:<12.4f}")

# ==================== 数据准备 ====================
def load_data():
    print("加载数据...")
    
    try:
        # 加载训练集
        train_df = pd.read_excel(Config.train_table_path)
        print(f"训练集列名: {train_df.columns.tolist()}")
        
        # 动态识别列名
        if 'index' in train_df.columns and 'IVIG抵抗1是0否' in train_df.columns:
            train_table_data = train_df.drop(['index', 'IVIG抵抗1是0否'], axis=1)
            train_indices = train_df['index'].values
            train_labels = train_df['IVIG抵抗1是0否'].values
        else:
            # 尝试自动识别
            index_col = train_df.columns[0]  # 假设第一列是index
            label_col = train_df.columns[-1]  # 假设最后一列是标签
            train_table_data = train_df.drop([index_col, label_col], axis=1)
            train_indices = train_df[index_col].values
            train_labels = train_df[label_col].values
            print(f"使用自动识别: index列='{index_col}', 标签列='{label_col}'")
        
        # 加载测试集
        test_df = pd.read_excel(Config.test_table_path)
        if 'index' in test_df.columns and 'IVIG抵抗1是0否' in test_df.columns:
            test_table_data = test_df.drop(['index', 'IVIG抵抗1是0否'], axis=1)
            test_indices = test_df['index'].values
            test_labels = test_df['IVIG抵抗1是0否'].values
        else:
            index_col = test_df.columns[0]
            label_col = test_df.columns[-1]
            test_table_data = test_df.drop([index_col, label_col], axis=1)
            test_indices = test_df[index_col].values
            test_labels = test_df[label_col].values
        
        # 更新配置
        Config.table_dim = train_table_data.shape[1]
        Config.num_classes = len(np.unique(np.concatenate([train_labels, test_labels])))
        
        print(f"表格维度: {Config.table_dim}")
        print(f"类别数量: {Config.num_classes}")
        print(f"训练集大小: {len(train_labels)}")
        print(f"测试集大小: {len(test_labels)}")
        print(f"标签分布 - 训练集: {np.bincount(train_labels)}")
        print(f"标签分布 - 测试集: {np.bincount(test_labels)}")
        
        # 创建数据集
        train_dataset = MultimodalDataset(
            train_table_data, train_indices, train_labels, 
            image_dir=Config.train_image_dir, is_train=True
        )
        
        test_dataset = MultimodalDataset(
            test_table_data, test_indices, test_labels, 
            image_dir=Config.test_image_dir, is_train=False
        )
        
        # 创建纯表格数据集 (仅使用训练集)
        full_table_dataset = MultimodalDataset(
            train_table_data, train_indices, train_labels, 
            image_dir=Config.train_image_dir, is_train=False
        )
        
        # 创建数据加载器
        train_loader = DataLoader(train_dataset, batch_size=Config.batch_size, 
                                 shuffle=True, num_workers=2, pin_memory=True)
        test_loader = DataLoader(test_dataset, batch_size=Config.batch_size, 
                                shuffle=False, num_workers=2, pin_memory=True)
        full_table_loader = DataLoader(full_table_dataset, batch_size=Config.batch_size, 
                                      shuffle=False, num_workers=2, pin_memory=True)
        
        return train_loader, test_loader, full_table_loader
    
    except Exception as e:
        print(f"数据加载错误: {e}")
        raise

# ==================== 两阶段训练 ====================
def pretrain_table_encoder(model, loader):
    """使用所有样本预训练表格编码器"""
    print("预训练表格编码器...")
    
    # 只训练表格相关部分
    params = list(model.table_encoder.parameters()) + list(model.classifier.parameters())
    optimizer = optim.AdamW(params, lr=Config.lr * 2)  # 稍高的学习率
    criterion = nn.CrossEntropyLoss()
    
    model.train()
    
    for epoch in range(min(5, Config.epochs // 3)):  # 预训练轮次减少
        total_loss = 0
        correct = 0
        total_samples = 0
        
        for batch_idx, batch in enumerate(loader):
            tables = batch['table'].to(Config.device)
            labels = batch['label'].to(Config.device)
            
            # 检查表格数据维度
            if tables.shape[1] != Config.table_dim:
                print(f"警告: 预训练中表格数据维度不匹配，期望 {Config.table_dim}，实际 {tables.shape[1]}")
                continue
            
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
            total_samples += labels.size(0)
            
            if batch_idx % 10 == 0:
                acc = correct / total_samples
                print(f'  预训练批次 {batch_idx}/{len(loader)}, Loss: {loss.item():.4f}, Acc: {acc:.4f}')
        
        epoch_acc = correct / total_samples
        print(f"预训练轮次 {epoch+1}/{min(5, Config.epochs//3)}: "
              f"Loss: {total_loss/len(loader):.4f} | "
              f"Acc: {epoch_acc:.4f}")

def train_model():
    # 加载数据
    train_loader, test_loader, full_table_loader = load_data()
    
    # 初始化模型 - 传入实际的表格维度
    model = MultimodalTransformer(Config.table_dim)
    trainer = Trainer(model)
    
    # 阶段1: 预训练表格编码器 (使用全部样本)
    print("=== 阶段1: 预训练表格编码器 ===")
    pretrain_table_encoder(model, full_table_loader)
    
    # 阶段2: 训练完整多模态模型
    print("\n=== 阶段2: 训练多模态模型 ===")
    trainer.train(train_loader, test_loader)

# ==================== 主程序 ====================
if __name__ == "__main__":
    # 创建必要的目录
    os.makedirs('data/train', exist_ok=True)
    os.makedirs('data/test', exist_ok=True)
    
    # 训练模型
    train_model()