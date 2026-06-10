from multimodel import MultimodalModel
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from PIL import Image
from torchvision import transforms
from sklearn.metrics import accuracy_score
import warnings
warnings.filterwarnings('ignore')

# 设置matplotlib参数
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

class Config:
    # 数据参数
    table_dim = 51
    num_classes = 2
    
    # 路径配置
    train_image_dir = 'G:/projects/muti-model/train'
    test_image_dir = 'G:/projects/muti-model/test'
    train_table_path = 'G:/projects/muti-model/output_csv/muti_train_img.csv'  
    test_table_path = 'G:/projects/muti-model/output_csv/muti_test_img.csv'
    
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
    
    # 模型参数
    dim = 256
    dropout = 0.1
    batch_size = 2
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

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
    lead_names = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']

# 内存优化的模型包装器
class MemoryEfficientModel(nn.Module):
    def __init__(self, original_model):
        super().__init__()
        self.original_model = original_model
        self.original_model.eval()
        
    def forward(self, table_data, ecg_leads, has_image=None):
        with torch.no_grad():
            return self.original_model(table_data, ecg_leads, has_image)

# 简化的数据加载
class LightweightMultimodalDataset(Dataset):
    def __init__(self, table_df, image_dir, is_train=True):
        self.table_data = table_df
        self.labels = table_df[Config.TARGET_FEATURE_NAME].values
        self.image_dir = image_dir
        self.is_train = is_train
        
        self.numeric_means = self.table_data[Config.NUMERIC_FEATURES].mean()
        self.numeric_stds = self.table_data[Config.NUMERIC_FEATURES].std() + 1e-6
        
        if 'index' not in self.table_data.columns:
            self.table_data['index'] = self.table_data.index
        self.table_data['index_int'] = self.table_data['index'].astype(int)
        
        self.precomputed_features = self._precompute_features()
    
    def _precompute_features(self):
        features = []
        for idx in range(len(self.table_data)):
            row = self.table_data.iloc[idx]
            feature_dict = {}
            for name in Config.FEATURE_NAMES:
                if name in Config.NUMERIC_FEATURES:
                    value = (row[name] - self.numeric_means[name]) / self.numeric_stds[name]
                    feature_dict[name] = value
                else:
                    feature_dict[name] = row[name]
            features.append(feature_dict)
        return features
    
    def _get_index_str(self, row):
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
    
    def __len__(self):
        return len(self.labels)
    
    def __getitem__(self, idx):
        row = self.table_data.iloc[idx]
        feature_dict = self.precomputed_features[idx]
        table_features = {k: torch.FloatTensor([v]) for k, v in feature_dict.items()}
        
        index_str = self._get_index_str(row)
        has_image = True
        for lead in Config.lead_names:
            img_path = os.path.join(self.image_dir, lead, f"{index_str}.png")
            if not os.path.exists(img_path):
                has_image = False
                break
        
        if has_image:
            ecg_images = torch.ones(12, 3, Config.target_height, Config.target_width) * 0.5
        else:
            ecg_images = torch.zeros(12, 3, Config.target_height, Config.target_width)
        
        return {
            'table': table_features,
            'ecg_leads': ecg_images,
            'label': torch.LongTensor([self.labels[idx]]),
            'has_image': torch.FloatTensor([float(has_image)]),
            'original_index': index_str,
            'row_index': idx
        }

def lightweight_collate_fn(batch):
    tables = {k: torch.stack([item['table'][k] for item in batch]) 
             for k in batch[0]['table'].keys()}
    ecg_leads = torch.stack([item['ecg_leads'] for item in batch])
    labels = torch.cat([item['label'] for item in batch])
    has_image = torch.cat([item['has_image'] for item in batch])
    original_indices = [item['original_index'] for item in batch]
    row_indices = [item['row_index'] for item in batch]
    
    return {
        'table': tables, 
        'ecg_leads': ecg_leads, 
        'label': labels, 
        'has_image': has_image,
        'original_indices': original_indices,
        'row_indices': row_indices
    }

# 专门的特征重要性分析类
class FeatureImportanceAnalyzer:
    def __init__(self, model, device):
        self.model = model
        self.device = device
        self.model.eval()
    
    def compute_detailed_feature_importance(self, dataloader, num_samples=None):
        print("Computing detailed feature importance for all samples...")
        
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        all_sample_importances = []
        sample_details = []
        
        with torch.no_grad():
            total_samples = len(dataloader.dataset) if num_samples is None else min(num_samples, len(dataloader.dataset))
            processed_samples = 0
            
            for batch_idx, batch in enumerate(dataloader):
                batch_size = batch['label'].size(0)
                
                for i in range(batch_size):
                    if num_samples is not None and processed_samples >= num_samples:
                        break
                    
                    single_table = {k: v[i:i+1].to(self.device) for k, v in batch['table'].items()}
                    single_ecg = batch['ecg_leads'][i:i+1].to(self.device)
                    single_has_image = batch['has_image'][i:i+1].to(self.device).bool()
                    
                    sample_index = batch['row_indices'][i]
                    original_index = batch['original_indices'][i]
                    true_label = batch['label'][i].item()
                    
                    original_output = F.softmax(self.model(single_table, single_ecg, single_has_image), dim=1)
                    original_prob = original_output[0, 1].item()
                    predicted_class = torch.argmax(original_output, dim=1)[0].item()
                    
                    feature_importance = {}
                    for feature_name in single_table.keys():
                        masked_table = {k: v.clone() for k, v in single_table.items()}
                        masked_table[feature_name] = torch.zeros_like(masked_table[feature_name])
                        
                        masked_output = F.softmax(self.model(masked_table, single_ecg, single_has_image), dim=1)
                        masked_prob = masked_output[0, 1].item()
                        
                        importance = original_prob - masked_prob
                        feature_importance[feature_name] = importance
                    
                    sample_info = {
                        'sample_id': processed_samples,
                        'original_index': original_index,
                        'dataset_index': sample_index,
                        'true_label': true_label,
                        'predicted_class': predicted_class,
                        'prediction_confidence': original_prob if predicted_class == 1 else 1 - original_prob,
                        'has_ecg_images': batch['has_image'][i].item() == 1.0
                    }
                    sample_info.update(feature_importance)
                    
                    all_sample_importances.append(feature_importance)
                    sample_details.append(sample_info)
                    
                    processed_samples += 1
                    
                    if processed_samples % 10 == 0:
                        print(f"Processed {processed_samples}/{total_samples} samples...")
                    
                    if processed_samples % 5 == 0 and torch.cuda.is_available():
                        torch.cuda.empty_cache()
                
                if num_samples is not None and processed_samples >= num_samples:
                    break
        
        print(f"Successfully processed {processed_samples} samples")
        
        importance_df = pd.DataFrame(sample_details)
        feature_stats = self._compute_feature_statistics(importance_df)
        
        return importance_df, feature_stats
    
    def _compute_feature_statistics(self, importance_df):
        feature_columns = [col for col in importance_df.columns if col not in 
                          ['sample_id', 'original_index', 'dataset_index', 'true_label', 
                           'predicted_class', 'prediction_confidence', 'has_ecg_images']]
        
        stats = {}
        for feature in feature_columns:
            values = importance_df[feature]
            # 转换为Python原生类型
            stats[feature] = {
                'mean_importance': float(values.mean()),
                'std_importance': float(values.std()),
                'median_importance': float(values.median()),
                'max_importance': float(values.max()),
                'min_importance': float(values.min()),
                'abs_mean_importance': float(values.abs().mean()),
                'positive_ratio': float((values > 0).mean()),
                'negative_ratio': float((values < 0).mean()),
                'rank': 0
            }
        
        sorted_features = sorted(stats.items(), 
                               key=lambda x: x[1]['abs_mean_importance'], 
                               reverse=True)
        
        for rank, (feature, _) in enumerate(sorted_features, 1):
            stats[feature]['rank'] = rank
        
        return stats
    
    def save_feature_importance_to_csv(self, importance_df, feature_stats, 
                                     base_filename='feature_importance'):
        # 1. 保存详细的样本级别重要性
        detailed_filename = f"{base_filename}_detailed.csv"
        importance_df.to_csv(detailed_filename, index=False, encoding='utf-8-sig')
        print(f"Detailed feature importance saved to: {detailed_filename}")
        
        # 2. 保存特征统计信息
        stats_df = pd.DataFrame.from_dict(feature_stats, orient='index')
        stats_df = stats_df.reset_index().rename(columns={'index': 'feature'})
        stats_df = stats_df.sort_values('rank')
        
        stats_filename = f"{base_filename}_statistics.csv"
        stats_df.to_csv(stats_filename, index=False, encoding='utf-8-sig')
        print(f"Feature statistics saved to: {stats_filename}")
        
        # 3. 保存排名前N的特征
        top_features = stats_df.head(20)[['feature', 'mean_importance', 'abs_mean_importance', 'rank']]
        top_filename = f"{base_filename}_top20.csv"
        top_features.to_csv(top_filename, index=False, encoding='utf-8-sig')
        print(f"Top 20 features saved to: {top_filename}")
        
        return detailed_filename, stats_filename, top_filename
    
    def create_feature_importance_report(self, importance_df, feature_stats, 
                                       save_plots=True):
        print("\nGenerating feature importance report...")
        
        os.makedirs('feature_importance_analysis', exist_ok=True)
        
        # 1. 总体特征重要性条形图
        stats_df = pd.DataFrame.from_dict(feature_stats, orient='index')
        stats_df = stats_df.sort_values('abs_mean_importance', ascending=True)
        
        plt.figure(figsize=(12, 10))
        
        top_25 = stats_df.tail(25)
        
        plt.subplot(2, 1, 1)
        colors = ['red' if x < 0 else 'blue' for x in top_25['mean_importance']]
        plt.barh(range(len(top_25)), top_25['mean_importance'], color=colors)
        plt.yticks(range(len(top_25)), top_25.index)
        plt.xlabel('Mean Feature Importance')
        plt.title('Top 25 Most Important Features (Mean Importance)')
        plt.grid(axis='x', alpha=0.3)
        
        for i, v in enumerate(top_25['mean_importance']):
            plt.text(v, i, f'{v:.3f}', va='center', fontsize=8)
        
        plt.subplot(2, 1, 2)
        plt.barh(range(len(top_25)), top_25['abs_mean_importance'], color='green', alpha=0.7)
        plt.yticks(range(len(top_25)), top_25.index)
        plt.xlabel('Absolute Mean Importance')
        plt.title('Top 25 Most Important Features (Absolute Mean Importance)')
        plt.grid(axis='x', alpha=0.3)
        
        for i, v in enumerate(top_25['abs_mean_importance']):
            plt.text(v, i, f'{v:.3f}', va='center', fontsize=8)
        
        plt.tight_layout()
        if save_plots:
            plt.savefig('feature_importance_analysis/feature_importance_barchart.png', 
                       dpi=300, bbox_inches='tight')
        plt.show()
        
        print("Feature importance visualizations completed!")

# 内存优化的可解释性分析类
class MemoryEfficientExplainer:
    def __init__(self, model, device):
        self.model = model
        self.device = device
        self.model.eval()
        self.feature_analyzer = FeatureImportanceAnalyzer(model, device)
    
    def run_comprehensive_feature_analysis(self, dataloader, num_samples=None, 
                                         save_results=True):
        print("Starting comprehensive feature importance analysis...")
        
        importance_df, feature_stats = self.feature_analyzer.compute_detailed_feature_importance(
            dataloader, num_samples
        )
        
        if save_results:
            detailed_file, stats_file, top_file = self.feature_analyzer.save_feature_importance_to_csv(
                importance_df, feature_stats
            )
            
            self.feature_analyzer.create_feature_importance_report(importance_df, feature_stats)
        
        return importance_df, feature_stats

# 修复后的主执行函数
def run_feature_importance_analysis(model_path='best_swin_model.pth', num_samples=50):
    device = Config.device
    print(f"Using device: {device}")
    
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    print("Loading trained model...")
    try:
        from multimodel import MultimodalModel
        model = MultimodalModel().to(device)
        model.load_state_dict(torch.load(model_path, map_location=device))
        print("Model loaded successfully!")
    except Exception as e:
        print(f"Error loading model: {e}")
        return None
    
    efficient_model = MemoryEfficientModel(model)
    efficient_model.eval()
    
    print("Loading test data...")
    test_df = pd.read_csv(Config.test_table_path)
    test_dataset = LightweightMultimodalDataset(test_df, Config.test_image_dir, is_train=False)
    test_loader = DataLoader(test_dataset, batch_size=1,
                           collate_fn=lightweight_collate_fn, shuffle=False)
    
    print("=" * 70)
    print("STARTING COMPREHENSIVE FEATURE IMPORTANCE ANALYSIS")
    print("=" * 70)
    
    explainer = MemoryEfficientExplainer(efficient_model, device)
    
    importance_df, feature_stats = explainer.run_comprehensive_feature_analysis(
        test_loader, num_samples=num_samples, save_results=True
    )
    
    # 修复后的打印代码
    print("\n" + "=" * 70)
    print("FEATURE IMPORTANCE ANALYSIS SUMMARY")
    print("=" * 70)
    
    stats_df = pd.DataFrame.from_dict(feature_stats, orient='index')
    stats_df = stats_df.sort_values('abs_mean_importance', ascending=False)
    
    print("\nTop 10 Most Important Features:")
    print("-" * 40)
    top_10 = stats_df.head(10)
    for i, (feature, row) in enumerate(top_10.iterrows(), 1):
        mean_imp = row['mean_importance']
        abs_mean_imp = row['abs_mean_importance']
        rank = row['rank']
        # 使用浮点数格式化而不是整数格式化
        print(f"{i:2d}. {feature:20s} | Mean: {mean_imp:7.4f} | "
              f"Abs Mean: {abs_mean_imp:7.4f} | Rank: {rank:2d}")
    
    print("\nTop 10 Least Important Features:")
    print("-" * 40)
    bottom_10 = stats_df.tail(10)
    for i, (feature, row) in enumerate(bottom_10.iterrows(), 1):
        mean_imp = row['mean_importance']
        abs_mean_imp = row['abs_mean_importance']
        rank = row['rank']
        print(f"{i:2d}. {feature:20s} | Mean: {mean_imp:7.4f} | "
              f"Abs Mean: {abs_mean_imp:7.4f} | Rank: {rank:2d}")
    
    print(f"\nAnalysis Statistics:")
    print(f"- Total samples analyzed: {len(importance_df)}")
    print(f"- Total features analyzed: {len(Config.FEATURE_NAMES)}")
    print(f"- Most important feature: {stats_df.index[0]} "
          f"(importance: {stats_df.iloc[0]['abs_mean_importance']:.4f})")
    print(f"- Least important feature: {stats_df.index[-1]} "
          f"(importance: {stats_df.iloc[-1]['abs_mean_importance']:.4f})")
    
    print("\n" + "=" * 70)
    print("FEATURE IMPORTANCE ANALYSIS COMPLETED SUCCESSFULLY!")
    print("=" * 70)
    
    # 显示生成的文件列表
    print("\nGenerated CSV files:")
    print("1. feature_importance_detailed.csv - 每个样本的详细特征重要性")
    print("2. feature_importance_statistics.csv - 所有特征的统计信息")
    print("3. feature_importance_top20.csv - 前20个最重要的特征")
    print("4. Check 'feature_importance_analysis' folder for visualization plots")
    
    return {
        'importance_dataframe': importance_df,
        'feature_statistics': feature_stats,
        'analysis_info': {
            'device': str(device),
            'total_samples_analyzed': len(importance_df),
            'total_features_analyzed': len(Config.FEATURE_NAMES),
            'analysis_timestamp': pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")
        }
    }

# 快速特征重要性分析
def quick_feature_importance_analysis(model_path='best_swin_model.pth', num_samples=20):
    print("Running quick feature importance analysis...")
    return run_feature_importance_analysis(model_path, num_samples)

if __name__ == "__main__":
    try:
        # 运行完整的特征重要性分析
        results = run_feature_importance_analysis(num_samples=200)
        
    except RuntimeError as e:
        if "out of memory" in str(e):
            print("\nGPU内存不足，尝试使用更少的样本...")
            results = quick_feature_importance_analysis(num_samples=20)
        else:
            print(f"Error: {e}")
            raise