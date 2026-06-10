# 专门用于调试的DataLoader版本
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
from test7 import Config
from test7 import MultimodalDataset
from test7 import MultimodalModel

# 专门用于调试的DataLoader版本
class DebugMultimodalDataset(Dataset):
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
            
        print(f"初始化Dataset: {len(self.table_data)} 个样本")
        print(f"图像目录: {self.image_dir}")
        print(f"前5个样本的index: {self.table_data['index'].head().tolist()}")
    
    def _find_ecg_file_for_lead(self, sample_idx, lead):
        """为特定样本和导联查找ECG文件 - 修复浮点数问题"""
        lead_dir = os.path.join(self.image_dir, lead)
        
        if not os.path.exists(lead_dir):
            return None, f"目录不存在: {lead_dir}"
        
        # 将浮点数转换为整数（这是关键修复）
        if isinstance(sample_idx, float):
            sample_idx = int(sample_idx)
        
        # 尝试多种可能的文件名格式
        possible_filenames = [
            f"{sample_idx}.png",
            f"sample_{sample_idx}.png",
            f"{sample_idx:04d}.png",
            f"{sample_idx:03d}.png",
            f"img_{sample_idx}.png",
            f"{sample_idx:06d}.png",
            f"ecg_{sample_idx}.png"
        ]
        
        for filename in possible_filenames:
            img_path = os.path.join(lead_dir, filename)
            if os.path.exists(img_path):
                file_size = os.path.getsize(img_path)
                if file_size > 0:
                    return img_path, f"找到文件: {filename} ({file_size} bytes)"
                else:
                    return None, f"文件为空: {filename}"
        
        # 列出目录中实际存在的文件
        try:
            actual_files = os.listdir(lead_dir)[:5]  # 只列出前5个
            return None, f"未找到匹配文件，目录中有: {actual_files}"
        except:
            return None, f"无法读取目录: {lead_dir}"
    
    def __len__(self):
        return len(self.labels)
    
    def __getitem__(self, idx):
        print(f"\n=== 调试样本 {idx} ===")
        
        row = self.table_data.iloc[idx]
        sample_idx = row['index']
        
        print(f"CSV行 {idx} -> sample_idx = {sample_idx}")
        
        # 处理表格特征
        table_features = {}
        for name in FEATURE_NAMES:
            if name in NUMERIC_FEATURES:
                value = (row[name] - self.numeric_means[name]) / self.numeric_stds[name]
                table_features[name] = torch.FloatTensor([value])
            else:
                table_features[name] = torch.FloatTensor([row[name]])
        
        print(f"表格特征处理完成")
        
        # 查找并加载ECG图像
        ecg_images = []
        has_image = True
        loaded_leads = 0
        debug_info = []
        
        for lead in self.lead_names:
            img_path, debug_msg = self._find_ecg_file_for_lead(sample_idx, lead)
            debug_info.append(f"{lead}: {debug_msg}")
            
            if img_path is not None:
                try:
                    with Image.open(img_path) as img:
                        print(f"成功打开 {lead} 图像: {img.size}, mode: {img.mode}")
                        img = img.convert('RGB')
                        
                        # 简化版resize（避免复杂的resize逻辑出错）
                        img = img.resize((Config.target_width, Config.target_height), Image.BILINEAR)
                        img_tensor = transforms.ToTensor()(img)
                        img_tensor = transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                                        std=[0.229, 0.224, 0.225])(img_tensor)
                        
                        ecg_images.append(img_tensor)
                        loaded_leads += 1
                        print(f"{lead} 导联加载成功")
                        
                except Exception as e:
                    print(f"{lead} 导联加载失败: {e}")
                    ecg_images.append(torch.zeros(3, Config.target_height, Config.target_width))
                    debug_info[-1] += f" (加载错误: {e})"
            else:
                print(f"{lead} 导联未找到文件")
                ecg_images.append(torch.zeros(3, Config.target_height, Config.target_width))
        
        # 判断是否有完整的ECG数据
        if loaded_leads < 12:
            has_image = False
            print(f"样本{idx}: 只加载了{loaded_leads}/12个导联，标记为无ECG")
        else:
            print(f"样本{idx}: 成功加载所有12个导联，标记为有ECG")
        
        print(f"has_image = {has_image}")
        
        # 如果是前3个样本，打印详细调试信息
        if idx < 3:
            print(f"\n详细调试信息 - 样本 {idx}:")
            for info in debug_info:
                print(f"  {info}")
        
        ecg_images = torch.stack(ecg_images)
        
        result = {
            'table': table_features,
            'ecg_leads': ecg_images,
            'label': torch.LongTensor([self.labels[idx]]),
            'has_image': torch.FloatTensor([float(has_image)])
        }
        
        print(f"返回结果: has_image = {result['has_image'].item()}")
        return result

def debug_dataloader():
    """专门的调试函数"""
    print("开始调试DataLoader...")
    
    # 加载数据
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
        print(f"\nCollate函数处理 {len(batch)} 个样本")
        tables = {k: torch.stack([item['table'][k] for item in batch]) 
                 for k in batch[0]['table'].keys()}
        ecg_leads = torch.stack([item['ecg_leads'] for item in batch])
        labels = torch.cat([item['label'] for item in batch])
        has_image = torch.cat([item['has_image'] for item in batch])
        
        print(f"Collate结果: has_image = {has_image.tolist()}")
        print(f"ECG样本数: {has_image.sum().item()}/{len(has_image)}")
        
        return {
            'table': tables, 
            'ecg_leads': ecg_leads, 
            'label': labels, 
            'has_image': has_image
        }
    
    # 创建调试数据集
    print("创建调试数据集...")
    debug_dataset = DebugMultimodalDataset(test_df, Config.test_image_dir, is_train=False)
    
    # 测试单个样本
    print("\n" + "="*60)
    print("测试单个样本获取...")
    
    try:
        sample_0 = debug_dataset[0]
        print(f"样本0 has_image: {sample_0['has_image'].item()}")
        
        sample_1 = debug_dataset[1]
        print(f"样本1 has_image: {sample_1['has_image'].item()}")
        
        sample_2 = debug_dataset[2]  
        print(f"样本2 has_image: {sample_2['has_image'].item()}")
        
    except Exception as e:
        print(f"单个样本获取出错: {e}")
        import traceback
        traceback.print_exc()
    
    # 测试DataLoader
    print("\n" + "="*60)
    print("测试DataLoader...")
    
    try:
        debug_loader = DataLoader(debug_dataset, batch_size=2, collate_fn=collate_fn)
        
        # 获取第一个batch
        batch = next(iter(debug_loader))
        
        print(f"第一个batch结果:")
        print(f"  batch大小: {len(batch['has_image'])}")
        print(f"  has_image: {batch['has_image'].tolist()}")
        print(f"  ECG样本数: {batch['has_image'].sum().item()}")
        
    except Exception as e:
        print(f"DataLoader测试出错: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    debug_dataloader()