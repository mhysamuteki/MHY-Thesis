import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image
import os
from config import Config


class MultimodalDataset(Dataset):
    def __init__(self, table_df, image_dir, transform=None, is_train=True):
        self.table_data = table_df
        self.labels = table_df[Config.TARGET_FEATURE_NAME].values
        self.image_dir = image_dir
        self.is_train = is_train
        
        self.lead_names = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 
                         'V1', 'V2', 'V3', 'V4', 'V5', 'V6']
        
        self.numeric_means = self.table_data[Config.NUMERIC_FEATURES].mean()
        self.numeric_stds = self.table_data[Config.NUMERIC_FEATURES].std() + 1e-6
        
        # 确保index列存在并转换为整数
        if 'index' not in self.table_data.columns:
            self.table_data['index'] = self.table_data.index
        
        # 将index列转换为整数，处理浮点数情况
        self.table_data['index_int'] = self.table_data['index'].astype(int)
    
    def _get_index_str(self, row):
        """统一处理索引格式，确保与图片名称匹配"""
        # 优先使用整数索引
        if 'index_int' in row:
            return str(int(row['index_int']))
        # 如果整数索引不存在，尝试处理浮点数索引
        elif 'index' in row:
            index_val = row['index']
            # 如果是浮点数，转换为整数
            if isinstance(index_val, float):
                return str(int(index_val))
            else:
                return str(index_val)
        else:
            return str(row.name)  # 使用行索引作为备选
    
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
        for name in Config.FEATURE_NAMES:
            if name in Config.NUMERIC_FEATURES:
                value = (row[name] - self.numeric_means[name]) / self.numeric_stds[name]
                table_features[name] = torch.FloatTensor([value])
            else:
                table_features[name] = torch.FloatTensor([row[name]])
        
        ecg_images = []
        has_image = True
        
        # 使用统一的索引获取方法
        index_str = self._get_index_str(row)
        
        # 调试信息（可选）
        if idx < 5:  # 只打印前5个样本的路径信息
            print(f"Sample {idx}: index_str={index_str}")
        
        for lead in self.lead_names:
            # 根据新的存储格式构建路径：image_dir/lead/index.png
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
                    print(f"Error loading image {img_path}: {e}")
                    has_image = False
                    break
            else:
                # 如果图片不存在，尝试其他可能的命名格式
                alt_paths = self._try_alternative_paths(index_str, lead)
                img_found = False
                
                for alt_path in alt_paths:
                    if os.path.exists(alt_path) and os.path.getsize(alt_path) > 0:
                        try:
                            with Image.open(alt_path) as img:
                                img = img.convert('RGB')
                                img_tensor = self._resize_lead(img, lead)
                                ecg_images.append(img_tensor)
                                img_found = True
                                break
                        except (IOError, OSError) as e:
                            continue
                
                if not img_found:
                    has_image = False
                    if idx < 10:  # 只打印前10个缺失图片的样本
                        print(f"Missing image for sample {idx}, lead {lead}: {img_path}")
                    break
        
        if not has_image or len(ecg_images) != 12:
            ecg_images = [torch.zeros(3, Config.target_height, Config.target_width) 
                         for _ in range(12)]
            has_image = False
            # 打印警告信息
            if idx < 10:  # 只打印前10个缺失图片的样本
                print(f"Warning: Sample {idx} (index={index_str}) missing ECG images")
        
        ecg_images = torch.stack(ecg_images)
        
        return {
            'table': table_features,
            'ecg_leads': ecg_images,
            'label': torch.LongTensor([self.labels[idx]]),
            'has_image': torch.FloatTensor([float(has_image)]),
            'original_index': index_str  # 添加原始索引用于调试
        }
    
    def _try_alternative_paths(self, index_str, lead):
        """尝试不同的图片路径命名格式"""
        alternative_paths = []
        
        # 主要路径：image_dir/lead/index.png
        main_path = os.path.join(self.image_dir, lead, f"{index_str}.png")
        alternative_paths.append(main_path)
        
        # 尝试不同的文件夹命名
        lead_variants = [lead, lead.upper(), lead.lower(), lead.capitalize()]
        for variant in lead_variants:
            path = os.path.join(self.image_dir, variant, f"{index_str}.png")
            if path not in alternative_paths:
                alternative_paths.append(path)
        
        # 尝试不同的文件扩展名
        extensions = ['.png', '.jpg', '.jpeg', '.PNG', '.JPG', '.JPEG']
        for ext in extensions:
            path = os.path.join(self.image_dir, lead, f"{index_str}{ext}")
            if path not in alternative_paths:
                alternative_paths.append(path)
        
        # 尝试带小数点的索引（如果原始索引是浮点数）
        try:
            float_index = float(index_str)
            if float_index != int(float_index):  # 如果确实有小数部分
                path = os.path.join(self.image_dir, lead, f"{float_index}.png")
                alternative_paths.append(path)
        except ValueError:
            pass
        
        return alternative_paths
    
    def validate_image_paths(self, max_samples=10):
        """验证图片路径是否正确匹配"""
        print("Validating image paths...")
        print(f"Image directory: {self.image_dir}")
        print(f"Expected structure: {self.image_dir}/lead_name/index.png")
        print()
        
        missing_count = 0
        
        for idx in range(min(len(self), max_samples)):
            row = self.table_data.iloc[idx]
            index_str = self._get_index_str(row)
            
            found_leads = 0
            missing_leads = []
            
            for lead in self.lead_names:
                img_path = os.path.join(self.image_dir, lead, f"{index_str}.png")
                if os.path.exists(img_path):
                    found_leads += 1
                else:
                    missing_leads.append(lead)
            
            if found_leads == 12:
                print(f"Sample {idx} (index={index_str}): ✓ All 12 leads found")
            else:
                print(f"Sample {idx} (index={index_str}): ✗ Only {found_leads}/12 leads found")
                print(f"  Missing leads: {missing_leads}")
                missing_count += 1
                
                # 检查目录结构
                if idx == 0:  # 只在第一个出错的样本检查目录结构
                    lead_dir = os.path.join(self.image_dir, self.lead_names[0])
                    if os.path.exists(lead_dir):
                        files_in_lead_dir = os.listdir(lead_dir)[:5]  # 只显示前5个文件
                        print(f"  Files in {lead_dir}: {files_in_lead_dir}")
        
        if missing_count > 0:
            print(f"\nWarning: {missing_count}/{min(len(self), max_samples)} samples have missing images")
            
            # 检查根目录结构
            print(f"\nRoot directory contents:")
            root_items = os.listdir(self.image_dir)
            for item in root_items[:10]:  # 只显示前10个
                item_path = os.path.join(self.image_dir, item)
                if os.path.isdir(item_path):
                    print(f"  📁 {item}/")
                else:
                    print(f"  📄 {item}")
            
            if len(root_items) > 10:
                print(f"  ... and {len(root_items) - 10} more items")
        else:
            print(f"\n✓ All checked samples have complete image sets!")
    
    def get_sample_info(self, idx):
        """获取样本的详细信息，用于调试"""
        row = self.table_data.iloc[idx]
        index_str = self._get_index_str(row)
        
        info = {
            'sample_index': idx,
            'table_index': index_str,
            'label': self.labels[idx],
            'image_paths': {}
        }
        
        for lead in self.lead_names:
            img_path = os.path.join(self.image_dir, lead, f"{index_str}.png")
            info['image_paths'][lead] = {
                'path': img_path,
                'exists': os.path.exists(img_path)
            }
        
        return info