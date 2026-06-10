from config import Config
from multimodel import MultimodalModel
from dataloader import MultimodalDataset

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
import torch
from matplotlib import colors
import os
import time

plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

class LargeSample2DPDPAnalyzer:
  
    
    def __init__(self, model_path, device=None):
        self.device = device or Config.device
        self.model = self._load_model(model_path)
        self.data_stats = {}
        self.ecg_cache = {}
        
    def _load_model(self, model_path):
        
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"模型文件不存在: {model_path}")
            
        model = MultimodalModel().to(self.device)
        model.load_state_dict(torch.load(model_path, map_location=self.device))
        model.eval()
        return model
    
    def load_and_prepare_data(self):
      
        train_df = pd.read_csv(Config.train_table_path)
        test_df = pd.read_csv(Config.test_table_path)
        all_df = pd.concat([train_df, test_df], ignore_index=True)
        
       
        self.data_stats['numeric_means'] = all_df[Config.NUMERIC_FEATURES].mean()
        self.data_stats['numeric_stds'] = all_df[Config.NUMERIC_FEATURES].std() + 1e-6
        self.data_stats['all_data'] = all_df
        
       
        self.train_dataset = MultimodalDataset(train_df, Config.train_image_dir, is_train=False)
        self.test_dataset = MultimodalDataset(test_df, Config.test_image_dir, is_train=False)
        
        print(f"训练集样本数: {len(self.train_dataset)}")
        print(f"测试集样本数: {len(self.test_dataset)}")
        
        return all_df
    
    def get_real_ecg_data(self, sample_index, dataset_type='train'):
        """获取真实的ECG数据"""
        cache_key = f"{dataset_type}_{sample_index}"
        
        if cache_key in self.ecg_cache:
            return self.ecg_cache[cache_key]
        
        try:
            if dataset_type == 'train':
                dataset = self.train_dataset
            else:
                dataset = self.test_dataset
            
          
            sample_data = dataset[sample_index]
            ecg_leads = sample_data['ecg_leads']
            has_image = sample_data['has_image']
            
          
            if ecg_leads.dim() == 4:
                ecg_leads = ecg_leads.unsqueeze(0)
            
            result = (ecg_leads.to(self.device), has_image.to(self.device).bool())
            self.ecg_cache[cache_key] = result
            return result
            
        except Exception as e:
            print(f"获取ECG数据失败 (样本 {sample_index}): {e}")
            raise e
    
    def model_predict_with_real_ecg(self, features_dict, sample_index, dataset_type='train'):
       
        with torch.no_grad():
            table_data = {}
            for feature_name in Config.FEATURE_NAMES:
                if feature_name in features_dict:
                    value = features_dict[feature_name]
                else:
                    value = 0.0
                
                table_data[feature_name] = torch.FloatTensor([[value]]).to(self.device)
            
          
            ecg_leads, has_image = self.get_real_ecg_data(sample_index, dataset_type)
            
            output = self.model(table_data, ecg_leads, has_image)
            prob = torch.softmax(output, dim=1)[0, 1].cpu().numpy()
            return prob
    
    def get_baseline_features(self):
        
        baseline_features = {}
        for feature_name in Config.FEATURE_NAMES:
            if feature_name in Config.NUMERIC_FEATURES:
                median_val = self.data_stats['all_data'][feature_name].median()
                value = (median_val - self.data_stats['numeric_means'][feature_name]) / self.data_stats['numeric_stds'][feature_name]
            else:
                mode_val = self.data_stats['all_data'][feature_name].mode()
                value = mode_val[0] if len(mode_val) > 0 else 0.0
            baseline_features[feature_name] = float(value)
        
        return baseline_features
    
    def compute_2d_pdp_for_sample_batch(self, feature1, feature2, sample_indices, dataset_type='train', grid_resolution=20):
        
        print(f"为 {len(sample_indices)} 个样本计算 {feature1} vs {feature2} 的二维偏依赖图...")
        
        all_df = self.data_stats['all_data']
        start_time = time.time()
        
       
        if feature1 in Config.NUMERIC_FEATURES:
            feat1_min = np.percentile(all_df[feature1], 5)
            feat1_max = np.percentile(all_df[feature1], 95)
            feat1_values = np.linspace(feat1_min, feat1_max, grid_resolution)
            feat1_values_std = (feat1_values - self.data_stats['numeric_means'][feature1]) / self.data_stats['numeric_stds'][feature1]
        else:
            unique_vals = all_df[feature1].unique()
            feat1_values = np.sort(unique_vals)
            feat1_values_std = feat1_values
        
       
        if feature2 in Config.NUMERIC_FEATURES:
            feat2_min = np.percentile(all_df[feature2], 5)
            feat2_max = np.percentile(all_df[feature2], 95)
            feat2_values = np.linspace(feat2_min, feat2_max, grid_resolution)
            feat2_values_std = (feat2_values - self.data_stats['numeric_means'][feature2]) / self.data_stats['numeric_stds'][feature2]
        else:
            unique_vals = all_df[feature2].unique()
            feat2_values = np.sort(unique_vals)
            feat2_values_std = feat2_values
        
       
        total_pdp_matrix = np.zeros((len(feat2_values), len(feat1_values)))
        valid_sample_count = 0
        
        total_grid_points = len(feat1_values_std) * len(feat2_values_std)
        total_computations = len(sample_indices) * total_grid_points
        
        print(f"总计算量: {total_computations} 次预测")
        print("开始批量计算...")
        
    
        for sample_idx, sample_index in enumerate(sample_indices):
            sample_start_time = time.time()
            print(f"处理样本 {sample_idx+1}/{len(sample_indices)} (索引: {sample_index})")
            
            try:
                sample_pdp_matrix = np.zeros((len(feat2_values), len(feat1_values)))
                baseline_features = self.get_baseline_features()
                
               
                computation_count = 0
                for i, feat1_val in enumerate(feat1_values_std):
                    for j, feat2_val in enumerate(feat2_values_std):
                        features_dict = baseline_features.copy()
                        features_dict[feature1] = float(feat1_val)
                        features_dict[feature2] = float(feat2_val)
                        
                        sample_pdp_matrix[j, i] = self.model_predict_with_real_ecg(
                            features_dict, sample_index, dataset_type
                        )
                        
                        computation_count += 1
                        if computation_count % 100 == 0:
                            elapsed = time.time() - sample_start_time
                            rate = computation_count / elapsed
                            remaining = (total_grid_points - computation_count) / rate
                            print(f"  进度: {computation_count}/{total_grid_points} "
                                  f"({computation_count/total_grid_points*100:.1f}%), "
                                  f"预计剩余: {remaining:.1f}秒")
                
                
                total_pdp_matrix += sample_pdp_matrix
                valid_sample_count += 1
                
                sample_time = time.time() - sample_start_time
                print(f"样本 {sample_index} 完成, 用时: {sample_time:.1f}秒")
                
            except Exception as e:
                print(f"样本 {sample_index} 处理失败: {e}")
                continue
        
        if valid_sample_count > 0:
           
            avg_pdp_matrix = total_pdp_matrix / valid_sample_count
            total_time = time.time() - start_time
            
            print(f"\n完成! 成功处理 {valid_sample_count}/{len(sample_indices)} 个样本")
            print(f"总用时: {total_time:.1f}秒")
            print(f"平均每个样本用时: {total_time/valid_sample_count:.1f}秒")
            
            return feat1_values, feat2_values, avg_pdp_matrix, valid_sample_count
        else:
            raise ValueError("没有成功处理任何样本")
    
    def plot_2d_pdp(self, feature1, feature2, feat1_vals, feat2_vals, pdp_matrix, 
                   sample_count, save_path=None):
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        
        
        contour_levels = np.linspace(np.min(pdp_matrix), np.max(pdp_matrix), 15)
        contour = ax1.contourf(feat1_vals, feat2_vals, pdp_matrix, 
                              levels=contour_levels, cmap='viridis', alpha=0.8)
        contour_lines = ax1.contour(feat1_vals, feat2_vals, pdp_matrix, 
                                   levels=contour_levels, colors='black', linewidths=0.5, alpha=0.7)
        ax1.clabel(contour_lines, inline=True, fontsize=8, fmt='%.4f')
        
        ax1.set_xlabel(feature1, fontsize=12, fontweight='bold')
        ax1.set_ylabel(feature2, fontsize=12, fontweight='bold')
        ax1.set_title(f'二维偏依赖图: {feature1} vs {feature2}\n(基于 {sample_count} 个样本)', 
                     fontsize=14, fontweight='bold')
        ax1.grid(True, alpha=0.3, linestyle='--')
        
        cbar = plt.colorbar(contour, ax=ax1)
        cbar.set_label('预测概率', fontsize=12, fontweight='bold')
        
        
        sns.heatmap(pdp_matrix, 
                   xticklabels=np.round(feat1_vals[::len(feat1_vals)//8], 2),
                   yticklabels=np.round(feat2_vals[::len(feat2_vals)//8], 2),
                   cmap='viridis', annot=False, ax=ax2, cbar_kws={'label': '预测概率'})
        ax2.set_xlabel(feature1, fontsize=12, fontweight='bold')
        ax2.set_ylabel(feature2, fontsize=12, fontweight='bold')
        ax2.set_title(f'热力图: {feature1} vs {feature2}', 
                     fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"已保存: {save_path}")
        
        plt.show()
        plt.close()

def large_scale_2d_pdp_analysis():
    
    print("开始大规模二维偏依赖分析...")
    

    analyzer = LargeSample2DPDPAnalyzer('best_swin_model.pth')
    analyzer.load_and_prepare_data()
    
 
    feature_pairs = [
        ('FeverDay', 'LabTestDay'),
        ('PCT1','r-GT'),
        ('WBC1','r-GT'),
        ('WBC1','IVIGDay'),
        ('PCT1','PDW1'),
        ('IVIGDay','r-GT'),
        ('DBIL','r-GT')
    ]
    
  
    os.makedirs('large_scale_2d_pdp', exist_ok=True)
    
    n_samples = 15
    dataset_type = 'train'
    
   
    max_samples = len(analyzer.train_dataset)
    if n_samples > max_samples:
        print(f"警告: 请求 {n_samples} 个样本，但只有 {max_samples} 个可用")
        n_samples = max_samples
    
    sample_indices = list(range(n_samples))
    print(f"\n使用 {n_samples} 个样本进行二维偏依赖分析")
    
   
    analysis_results = []
    
   
    for feature1, feature2 in feature_pairs:
        if feature1 in Config.FEATURE_NAMES and feature2 in Config.FEATURE_NAMES:
            try:
                print(f"\n{'='*60}")
                print(f"分析特征对: {feature1} vs {feature2}")
                print(f"{'='*60}")
                
              
                feat1_vals, feat2_vals, avg_pdp_matrix, valid_count = analyzer.compute_2d_pdp_for_sample_batch(
                    feature1, feature2, sample_indices, dataset_type, grid_resolution=50
                )
                
                save_path = f'large_scale_2d_pdp/2d_pdp_{feature1}_{feature2}.png'
                analyzer.plot_2d_pdp(feature1, feature2, feat1_vals, feat2_vals, 
                                   avg_pdp_matrix, valid_count, save_path)
               
                np.savez(f'large_scale_2d_pdp/2d_pdp_data_{feature1}_{feature2}.npz',
                        feature1_values=feat1_vals,
                        feature2_values=feat2_vals,
                        pdp_matrix=avg_pdp_matrix,
                        sample_count=valid_count)
                
                prob_min = np.min(avg_pdp_matrix)
                prob_max = np.max(avg_pdp_matrix)
                prob_range = prob_max - prob_min
                prob_mean = np.mean(avg_pdp_matrix)
                
                result = {
                    'feature1': feature1,
                    'feature2': feature2,
                    'sample_count': valid_count,
                    'min_prob': prob_min,
                    'max_prob': prob_max,
                    'prob_range': prob_range,
                    'mean_prob': prob_mean
                }
                analysis_results.append(result)
                
                if prob_range > 0.1:
                    strength = "强交互作用"
                elif prob_range > 0.01:
                    strength = "中等交互作用"
                elif prob_range > 0.001:
                    strength = "弱交互作用"
                else:
                    strength = "极弱交互作用"
                
                print(f"\n交互作用分析:")
                print(f"  概率范围: {prob_range:.6f}")
                print(f"  强度: {strength}")
                
            except Exception as e:
                print(f"分析特征对 {feature1}-{feature2} 时出错: {e}")
                continue
    
    if analysis_results:
        results_df = pd.DataFrame(analysis_results)
        results_df = results_df.sort_values('prob_range', ascending=False)
        results_df.to_csv('large_scale_2d_pdp/analysis_summary.csv', index=False)
        
        print(f"\n{'='*60}")
        print("分析汇总:")
        print(f"{'='*60}")
        for result in analysis_results:
            print(f"{result['feature1']} vs {result['feature2']}: "
                  f"范围={result['prob_range']:.6f}")
    
    print(f"\n所有二维偏依赖分析完成！结果保存在 'large_scale_2d_pdp' 目录中")

if __name__ == "__main__":
    large_scale_2d_pdp_analysis()