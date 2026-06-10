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
    
    # ECG Transformer参数
    ecg_num_heads = 8
    ecg_hidden_dim = 512
    ecg_transformer_layers = 4
    dim = 256
    dropout = 0.1
    
    # 训练参数
    batch_size = 4
    epochs = 100
    lr = 5e-5
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 目标标签列名
TARGET_FEATURE_NAME = "IVIG"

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
        x = x + self.pos_embed
        
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        
        x = self.transformer(x)
        cls_feature = x[:, 0]
        
        return self.proj(self.norm(cls_feature))

# ==================== 单模态ECG模型 ====================
class ECGOnlyModel(nn.Module):
    def __init__(self):
        super().__init__()
        
        # ECG处理流程
        self.lead_encoder = LeadSwinEncoder()
        self.lead_transformer = LeadTransformer()
        
        # 分类头
        self.classifier = nn.Sequential(
            nn.LayerNorm(Config.dim),
            nn.Linear(Config.dim, Config.dim // 2),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(Config.dim // 2, Config.num_classes)
        )

    def forward(self, ecg_leads, has_image=None):
        # 处理ECG图像
        if has_image is None:
            # 所有样本都有图像
            lead_features = self.lead_encoder(ecg_leads)
            ecg_feat = self.lead_transformer(lead_features)  # [batch, 256]
        else:
            # 处理部分有图像的样本
            ecg_feat = torch.zeros(ecg_leads.size(0), Config.dim, 
                                 dtype=torch.float32,
                                 device=ecg_leads.device)  # [batch, 256]
            if has_image.any():
                with torch.cuda.amp.autocast(enabled=False):
                    ecg_subset = ecg_leads[has_image].float()
                    lead_features = self.lead_encoder(ecg_subset)
                    ecg_output = self.lead_transformer(lead_features)  # [subset, 256]
                    ecg_feat[has_image] = ecg_output.float()
        
        return self.classifier(ecg_feat)

# ==================== 数据加载器 ====================
def collate_fn(batch):
    """全局collate函数，避免序列化问题"""
    ecg_leads = torch.stack([item['ecg_leads'] for item in batch])
    labels = torch.cat([item['label'] for item in batch])
    has_image = torch.cat([item['has_image'] for item in batch])
    
    return {
        'ecg_leads': ecg_leads, 
        'label': labels, 
        'has_image': has_image
    }

class ECGOnlyDataset(Dataset):
    def __init__(self, table_df, image_dir, transform=None, is_train=True):
        self.table_data = table_df
        self.labels = table_df[TARGET_FEATURE_NAME].values
        self.image_dir = image_dir
        self.is_train = is_train
        
        self.lead_names = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 
                         'V1', 'V2', 'V3', 'V4', 'V5', 'V6']
        
        if 'index' not in self.table_data.columns:
            self.table_data['index'] = self.table_data.index
            
        # 预计算文件路径缓存
        self.ecg_paths_cache = {}
        self._precompute_ecg_paths()
    
    def _precompute_ecg_paths(self):
        """预计算所有样本的ECG文件路径"""
        print("Precomputing ECG paths...")
        for idx in range(len(self.table_data)):
            row = self.table_data.iloc[idx]
            sample_idx = row['index']
            
            for lead in self.lead_names:
                path = self._find_ecg_file_for_lead(sample_idx, lead)
                self.ecg_paths_cache[(sample_idx, lead)] = path
    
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
        
        # 加载ECG图像
        ecg_images = []
        has_image = True
        loaded_leads = 0
        
        for lead in self.lead_names:
            cache_key = (sample_idx, lead)
            img_path = self.ecg_paths_cache.get(cache_key)
            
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
                except Exception as e:
                    # print(f"Error loading image {img_path}: {e}")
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
            'ecg_leads': ecg_images,
            'label': torch.LongTensor([self.labels[idx]]),
            'has_image': torch.BoolTensor([has_image])
        }

# ==================== 评估指标计算 ====================
def calculate_metrics(y_true, y_pred_prob):
    """计算评估指标"""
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

def plot_training_curves(train_metrics_history, test_metrics_history):
    """绘制训练曲线"""
    epochs = range(1, len(train_metrics_history) + 1)
    
    plt.figure(figsize=(15, 5))
    
    # AUC曲线
    plt.subplot(1, 3, 1)
    plt.plot(epochs, [m['auc'] for m in train_metrics_history], 'b-', label='Train AUC')
    plt.plot(epochs, [m['auc'] for m in test_metrics_history], 'r-', label='Test AUC')
    plt.title('AUC Curve')
    plt.xlabel('Epoch')
    plt.ylabel('AUC')
    plt.legend()
    plt.grid(True)
    
    # 准确率曲线
    plt.subplot(1, 3, 2)
    plt.plot(epochs, [m['accuracy'] for m in train_metrics_history], 'b-', label='Train Accuracy')
    plt.plot(epochs, [m['accuracy'] for m in test_metrics_history], 'r-', label='Test Accuracy')
    plt.title('Accuracy Curve')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True)
    
    # 敏感性和特异性曲线
    plt.subplot(1, 3, 3)
    plt.plot(epochs, [m['sensitivity'] for m in train_metrics_history], 'b-', label='Train Sensitivity')
    plt.plot(epochs, [m['sensitivity'] for m in test_metrics_history], 'r-', label='Test Sensitivity')
    plt.plot(epochs, [m['specificity'] for m in train_metrics_history], 'b--', label='Train Specificity')
    plt.plot(epochs, [m['specificity'] for m in test_metrics_history], 'r--', label='Test Specificity')
    plt.title('Sensitivity & Specificity')
    plt.xlabel('Epoch')
    plt.ylabel('Score')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig('training_curves.png', dpi=300, bbox_inches='tight')
    plt.show()

# ==================== 训练流程 ====================
def train_ecg_only():
    # 设置随机种子
    torch.manual_seed(42)
    np.random.seed(42)
    
    # 加载数据
    print("Loading data...")
    train_df = pd.read_csv(Config.train_table_path)
    test_df = pd.read_csv(Config.test_table_path)
    
    print(f"Train samples: {len(train_df)}")
    print(f"Test samples: {len(test_df)}")
    print(f"Label distribution in train: {train_df[TARGET_FEATURE_NAME].value_counts().to_dict()}")
    print(f"Label distribution in test: {test_df[TARGET_FEATURE_NAME].value_counts().to_dict()}")
    
    # 创建数据集和数据加载器 - 设置num_workers=0避免多进程问题
    train_dataset = ECGOnlyDataset(train_df, Config.train_image_dir, is_train=True)
    test_dataset = ECGOnlyDataset(test_df, Config.test_image_dir, is_train=False)
    
    train_loader = DataLoader(train_dataset, batch_size=Config.batch_size,
                            shuffle=True, collate_fn=collate_fn, num_workers=0)  # num_workers=0
    test_loader = DataLoader(test_dataset, batch_size=Config.batch_size,
                           collate_fn=collate_fn, num_workers=0)  # num_workers=0
    
    print(f"Train batches: {len(train_loader)}")
    print(f"Test batches: {len(test_loader)}")
    
    # 检查数据加载
    print("Checking data loading...")
    sample_batch = next(iter(train_loader))
    print(f"ECG leads shape: {sample_batch['ecg_leads'].shape}")
    print(f"Labels shape: {sample_batch['label'].shape}")
    print(f"Has image: {sample_batch['has_image'].sum().item()}/{len(sample_batch['has_image'])}")
    
    # 初始化模型
    print("Initializing model...")
    model = ECGOnlyModel().to(Config.device)
    
    # 计算参数数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=Config.lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=Config.epochs, eta_min=1e-6)
    
    # 混合精度训练
    scaler = torch.cuda.amp.GradScaler()
    
    # 训练历史记录
    train_metrics_history = []
    test_metrics_history = []
    best_auc = 0
    
    print("Starting training...")
    for epoch in range(Config.epochs):
        # 训练阶段
        model.train()
        train_preds, train_labels = [], []
        train_losses = []
        
        for batch_idx, batch in enumerate(train_loader):
            ecg_leads = batch['ecg_leads'].to(Config.device)
            labels = batch['label'].to(Config.device).squeeze()
            has_image = batch['has_image'].to(Config.device).bool()
            
            optimizer.zero_grad()
            
            with torch.cuda.amp.autocast():
                outputs = model(ecg_leads, has_image)
                loss = criterion(outputs, labels)
            
            train_preds.append(torch.softmax(outputs.float().detach().cpu(), dim=1))
            train_labels.append(labels.detach().cpu())
            train_losses.append(loss.item())
            
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            if (batch_idx + 1) % 10 == 0:
                print(f'Epoch: {epoch+1}/{Config.epochs} [{batch_idx+1}/{len(train_loader)}] '
                      f'Loss: {loss.item():.4f}')
        
        scheduler.step()
        
        # 计算训练集指标
        train_y_true = torch.cat(train_labels).numpy()
        train_y_pred_prob = torch.cat(train_preds).numpy()[:, 1]
        train_metrics = calculate_metrics(train_y_true, train_y_pred_prob)
        train_metrics['loss'] = np.mean(train_losses)
        train_metrics_history.append(train_metrics)
        
        # 验证阶段
        model.eval()
        test_preds, test_labels = [], []
        test_losses = []
        
        with torch.no_grad():
            for batch in test_loader:
                ecg_leads = batch['ecg_leads'].to(Config.device)
                labels = batch['label'].to(Config.device).squeeze()
                has_image = batch['has_image'].to(Config.device).bool()
                
                with torch.cuda.amp.autocast():
                    outputs = model(ecg_leads, has_image)
                    loss = criterion(outputs, labels)
                
                test_preds.append(torch.softmax(outputs.float(), dim=1).cpu())
                test_labels.append(labels.cpu())
                test_losses.append(loss.item())
        
        test_y_true = torch.cat(test_labels).numpy()
        test_y_pred_prob = torch.cat(test_preds).numpy()[:, 1]
        test_metrics = calculate_metrics(test_y_true, test_y_pred_prob)
        test_metrics['loss'] = np.mean(test_losses)
        test_metrics_history.append(test_metrics)
        
        # 输出训练结果
        print(f"\nEpoch {epoch+1}/{Config.epochs}")
        print(f"Train - Loss: {train_metrics['loss']:.4f}, AUC: {train_metrics['auc']:.4f}, "
              f"Acc: {train_metrics['accuracy']:.4f}, Sens: {train_metrics['sensitivity']:.4f}, "
              f"Spec: {train_metrics['specificity']:.4f}")
        print(f"Test  - Loss: {test_metrics['loss']:.4f}, AUC: {test_metrics['auc']:.4f}, "
              f"Acc: {test_metrics['accuracy']:.4f}, Sens: {test_metrics['sensitivity']:.4f}, "
              f"Spec: {test_metrics['specificity']:.4f}")
        print(f"Learning rate: {scheduler.get_last_lr()[0]:.2e}")
        
        # 保存最佳模型
        if test_metrics['auc'] > best_auc:
            best_auc = test_metrics['auc']
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'train_metrics': train_metrics,
                'test_metrics': test_metrics,
                'best_auc': best_auc
            }, 'best_ecg_only_model.pth')
            print(f"New best model saved with AUC: {best_auc:.4f}")
        
        # 清理GPU内存
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    
    # 训练结束，绘制曲线
    print("\nTraining completed!")
    print(f"Best test AUC: {best_auc:.4f}")
    
    # 绘制训练曲线
    plot_training_curves(train_metrics_history, test_metrics_history)
    
    # 加载最佳模型进行最终测试
    print("\nLoading best model for final evaluation...")
    checkpoint = torch.load('best_ecg_only_model.pth')
    model.load_state_dict(checkpoint['model_state_dict'])
    
    model.eval()
    final_test_preds, final_test_labels = [], []
    
    with torch.no_grad():
        for batch in test_loader:
            ecg_leads = batch['ecg_leads'].to(Config.device)
            labels = batch['label'].to(Config.device).squeeze()
            has_image = batch['has_image'].to(Config.device).bool()
            
            with torch.cuda.amp.autocast():
                outputs = model(ecg_leads, has_image)
            
            final_test_preds.append(torch.softmax(outputs.float(), dim=1).cpu())
            final_test_labels.append(labels.cpu())
    
    final_test_y_true = torch.cat(final_test_labels).numpy()
    final_test_y_pred_prob = torch.cat(final_test_preds).numpy()[:, 1]
    final_metrics = calculate_metrics(final_test_y_true, final_test_y_pred_prob)
    
    print("\nFinal Test Results:")
    print(f"AUC: {final_metrics['auc']:.4f}")
    print(f"Accuracy: {final_metrics['accuracy']:.4f}")
    print(f"Sensitivity: {final_metrics['sensitivity']:.4f}")
    print(f"Specificity: {final_metrics['specificity']:.4f}")
    print(f"Optimal Threshold: {final_metrics['optimal_threshold']:.4f}")

if __name__ == "__main__":
    print("ECG Only Model Training")
    print(f"Using device: {Config.device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name()}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    
    train_ecg_only()