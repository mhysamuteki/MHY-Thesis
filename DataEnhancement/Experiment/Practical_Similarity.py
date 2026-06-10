import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import OneClassSVM
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.spatial import distance
from scipy.stats import wasserstein_distance, energy_distance, chi2_contingency
from sklearn.ensemble import HistGradientBoostingClassifier
from xgboost import XGBClassifier
import warnings
warnings.filterwarnings("ignore")

# 设置中文显示
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


class EnhancedSyntheticDataEvaluator:
    def __init__(self, train_data_path, test_data_path, synthetic_data_paths, target_column):
        """
        初始化评估器 - 包含WD/JSD和卡方检验
        """
        self.train_df = self._load_data(train_data_path)
        self.test_df = self._load_data(test_data_path)
        self.synthetic_df = {name: self._load_data(path) for name, path in synthetic_data_paths.items()}
        self.target_column = target_column
        self.evaluation_results = {}
        
        # 验证数据一致性
        self._validate_data_consistency()
        # 预处理数据
        self._preprocess_data()
        
        # 准备训练和测试数据
        self.X_train_real = self.train_df.drop(self.target_column, axis=1)
        self.y_train_real = self.train_df[self.target_column]
        self.X_test = self.test_df.drop(self.target_column, axis=1)
        self.y_test = self.test_df[self.target_column]

    def _load_data(self, file_path):
        """加载CSV数据"""
        try:
            if file_path.endswith('.csv'):
                return pd.read_csv(file_path)
            raise ValueError("仅支持CSV格式数据")
        except Exception as e:
            print(f"加载数据 {file_path} 时出错: {e}")
            return pd.DataFrame()

    def _validate_data_consistency(self):
        """验证所有数据集的特征一致性"""
        train_cols = set(self.train_df.columns)
        
        if set(self.test_df.columns) != train_cols:
            raise ValueError("训练集与测试集特征不一致")
        
        for name, df in self.synthetic_df.items():
            if df.empty:
                print(f"警告: 合成数据 {name} 为空，跳过")
                continue
            if set(df.columns) != train_cols:
                raise ValueError(f"合成数据 {name} 与训练集特征不一致")

    def _preprocess_data(self):
        """预处理数据：编码分类变量"""
        all_data = [self.train_df, self.test_df] 
        all_data.extend([df for df in self.synthetic_df.values() if not df.empty])
        combined = pd.concat(all_data, ignore_index=True)
        
        self.label_encoders = {}
        for col in combined.columns:
            if combined[col].dtype == 'object' or combined[col].dtype.name == 'category':
                le = LabelEncoder()
                combined[col] = combined[col].fillna(combined[col].mode()[0] if not combined[col].mode().empty else 'missing')
                non_null_data = combined[col].astype(str)
                le.fit(non_null_data)
                self.label_encoders[col] = le
        
        for col, le in self.label_encoders.items():
            self.train_df[col] = self._safe_encode(self.train_df[col], le)
            self.test_df[col] = self._safe_encode(self.test_df[col], le)
            
            for name in self.synthetic_df:
                if not self.synthetic_df[name].empty:
                    self.synthetic_df[name][col] = self._safe_encode(self.synthetic_df[name][col], le)
    
    def _safe_encode(self, series, encoder):
        """安全地编码数据"""
        series = series.copy()
        series = series.fillna(series.mode()[0] if not series.mode().empty else encoder.classes_[0])
        series = series.astype(str)
        
        valid_mask = series.isin(encoder.classes_)
        if not valid_mask.all():
            most_common = encoder.classes_[0]
            series[~valid_mask] = most_common
        
        return encoder.transform(series)

    def _calculate_wasserstein_distance(self, real_data, synth_data):
        """
        计算Wasserstein距离（推土机距离）
        值越小表示分布越相似
        """
        try:
            min_samples = min(len(real_data), len(synth_data))
            if min_samples < 10:
                return 1.0  # 默认最大值
                
            # 对每个特征计算WD，然后取平均
            wd_scores = []
            for i in range(real_data.shape[1]):
                try:
                    wd = wasserstein_distance(real_data[:, i], synth_data[:, i])
                    wd_scores.append(wd)
                except:
                    continue
            
            if not wd_scores:
                return 1.0
                
            avg_wd = np.mean(wd_scores)
            # 归一化到0-1范围（越小越好）
            normalized_wd = min(avg_wd, 1.0)  # 假设最大距离为1
            return normalized_wd
            
        except Exception as e:
            print(f"计算Wasserstein距离时出错: {e}")
            return 1.0

    def _calculate_js_divergence(self, real_data, synth_data, bins=50):
        """
        计算Jensen-Shannon散度
        值越小表示分布越相似
        """
        try:
            min_samples = min(len(real_data), len(synth_data))
            if min_samples < 10:
                return 1.0  # 默认最大值
            
            def kl_divergence(p, q):
                """计算KL散度"""
                p = np.clip(p, 1e-10, 1)
                q = np.clip(q, 1e-10, 1)
                return np.sum(p * np.log(p / q))
            
            def js_divergence(p, q):
                """计算JS散度"""
                m = 0.5 * (p + q)
                return 0.5 * kl_divergence(p, m) + 0.5 * kl_divergence(q, m)
            
            jsd_scores = []
            for i in range(real_data.shape[1]):
                try:
                    # 计算特征的直方图
                    min_val = min(np.min(real_data[:, i]), np.min(synth_data[:, i]))
                    max_val = max(np.max(real_data[:, i]), np.max(synth_data[:, i]))
                    
                    if min_val == max_val:
                        continue
                        
                    real_hist, _ = np.histogram(real_data[:, i], bins=bins, range=(min_val, max_val), density=True)
                    synth_hist, _ = np.histogram(synth_data[:, i], bins=bins, range=(min_val, max_val), density=True)
                    
                    jsd = js_divergence(real_hist, synth_hist)
                    jsd_scores.append(jsd)
                except:
                    continue
            
            if not jsd_scores:
                return 1.0
                
            avg_jsd = np.mean(jsd_scores)
            # JS散度范围是[0, 1]，但实际值通常较小
            normalized_jsd = min(avg_jsd, 1.0)
            return normalized_jsd
            
        except Exception as e:
            print(f"计算JS散度时出错: {e}")
            return 1.0

    def _calculate_chi_square_test(self, real_data, synth_data, categorical_columns=None):
        """
        计算卡方检验p值
        p值越接近1表示分布越相似
        """
        try:
            if categorical_columns is None:
                # 自动识别分类列（整数类型且取值较少）
                categorical_columns = []
                for i in range(real_data.shape[1]):
                    unique_real = len(np.unique(real_data[:, i]))
                    unique_synth = len(np.unique(synth_data[:, i]))
                    if unique_real <= 20 and unique_synth <= 20:  # 假设取值少于20的为分类变量
                        categorical_columns.append(i)
            
            chi2_pvalues = []
            for col_idx in categorical_columns:
                try:
                    # 创建列联表
                    real_values = real_data[:, col_idx]
                    synth_values = synth_data[:, col_idx]
                    
                    # 获取所有可能的类别
                    all_categories = np.unique(np.concatenate([real_values, synth_values]))
                    
                    # 构建观察频数表
                    real_counts = np.array([np.sum(real_values == cat) for cat in all_categories])
                    synth_counts = np.array([np.sum(synth_values == cat) for cat in all_categories])
                    
                    observed = np.vstack([real_counts, synth_counts])
                    
                    # 执行卡方检验
                    chi2, p_value, dof, expected = chi2_contingency(observed)
                    chi2_pvalues.append(p_value)
                    
                except Exception as e:
                    print(f"计算列 {col_idx} 的卡方检验时出错: {e}")
                    continue
            
            if not chi2_pvalues:
                return 0.0  # 默认最小值
                
            avg_pvalue = np.mean(chi2_pvalues)
            return avg_pvalue
            
        except Exception as e:
            print(f"计算卡方检验时出错: {e}")
            return 0.0

    def _calculate_alpha_precision(self, real_data, synth_data):
        """计算α-Precision"""
        try:
            min_samples = min(len(real_data), len(synth_data))
            if min_samples < 10:
                return 0.5
                
            scaler = StandardScaler()
            real_scaled = scaler.fit_transform(real_data)
            synth_scaled = scaler.transform(synth_data)
            
            oc_svm = OneClassSVM(kernel='rbf', gamma='scale', nu=0.1)
            oc_svm.fit(real_scaled)
            
            predictions = oc_svm.predict(synth_scaled)
            alpha_precision = np.mean(predictions == 1)
            return max(0, min(alpha_precision, 1))
            
        except Exception as e:
            print(f"计算α-Precision时出错: {e}")
            return 0.5

    def _calculate_beta_recall(self, real_data, synth_data):
        """计算β-Recall"""
        try:
            min_samples = min(len(real_data), len(synth_data))
            if min_samples < 10:
                return 0.5
                
            scaler = StandardScaler()
            real_scaled = scaler.fit_transform(real_data)
            synth_scaled = scaler.transform(synth_data)
            
            n_neighbors = min(5, len(real_scaled) // 10, len(synth_scaled) // 10)
            if n_neighbors < 1:
                n_neighbors = 1
                
            nn_synth = NearestNeighbors(n_neighbors=n_neighbors)
            nn_synth.fit(synth_scaled)
            
            distances_real, _ = nn_synth.kneighbors(real_scaled)
            avg_dist_real = np.mean(distances_real[:, 1:]) if n_neighbors > 1 else np.mean(distances_real)
            
            distances_synth, _ = nn_synth.kneighbors(synth_scaled)
            avg_dist_synth = np.mean(distances_synth[:, 1:]) if n_neighbors > 1 else np.mean(distances_synth)
            
            if avg_dist_synth == 0:
                return 0.5
                
            beta_recall = 1 - (avg_dist_real / avg_dist_synth)
            return max(0, min(beta_recall, 1))
            
        except Exception as e:
            print(f"计算β-Recall时出错: {e}")
            return 0.5

    def _calculate_authenticity(self, real_data, synth_data, n_runs=3):
        """计算真实性"""
        try:
            min_samples = min(len(real_data), len(synth_data))
            if min_samples < 10:
                return 0.5
                
            combined_data = np.vstack([real_data, synth_data])
            
            pca = PCA(n_components=min(5, combined_data.shape[1]))
            combined_pca = pca.fit_transform(combined_data)
            real_pca = combined_pca[:len(real_data)]
            synth_pca = combined_pca[len(real_data):]
            
            authenticity_scores = []
            
            for _ in range(n_runs):
                n_samples = min(500, len(real_data), len(synth_data))
                real_sample = real_pca[np.random.choice(len(real_pca), n_samples, replace=False)]
                synth_sample = synth_pca[np.random.choice(len(synth_pca), n_samples, replace=False)]
                
                wasserstein_dist = 0
                for i in range(real_sample.shape[1]):
                    wasserstein_dist += wasserstein_distance(real_sample[:, i], synth_sample[:, i])
                wasserstein_dist /= real_sample.shape[1]
                
                authenticity_score = np.exp(-wasserstein_dist)
                authenticity_scores.append(authenticity_score)
            
            return np.mean(authenticity_scores)
            
        except Exception as e:
            print(f"计算Authenticity时出错: {e}")
            return 0.5

    def _calculate_detection_aucroc(self, real_data, synth_data):
        """计算可检测性"""
        try:
            min_samples = min(len(real_data), len(synth_data))
            if min_samples < 20:
                return 0.5
                
            real_labels = np.zeros(len(real_data))
            synth_labels = np.ones(len(synth_data))
            
            X = np.vstack([real_data, synth_data])
            y = np.concatenate([real_labels, synth_labels])
            
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.3, random_state=42, stratify=y
            )
            
            clf = RandomForestClassifier(n_estimators=50, random_state=42)
            clf.fit(X_train, y_train)
            
            y_pred_proba = clf.predict_proba(X_test)[:, 1]
            aucroc = roc_auc_score(y_test, y_pred_proba)
            
            return aucroc
            
        except Exception as e:
            print(f"计算检测AUCROC时出错: {e}")
            return 0.5

    def _calculate_ood_aucroc(self, real_data, synth_data, real_labels):
        """计算OOD AUCROC"""
        try:
            min_samples = min(len(real_data), len(synth_data))
            if min_samples < 20:
                return 0.5
            
            X_real_train, X_real_ood, y_real_train, y_real_ood = train_test_split(
                real_data, real_labels, test_size=0.3, random_state=42, stratify=real_labels
            )
            
            X_synth = synth_data
            y_synth = np.random.choice(np.unique(real_labels), size=len(synth_data))
            
            model = RandomForestClassifier(n_estimators=100, random_state=42)
            model.fit(X_synth, y_synth)
            
            y_pred_proba = model.predict_proba(X_real_ood)
            
            if len(np.unique(y_real_ood)) > 2:
                ood_aucroc = roc_auc_score(y_real_ood, y_pred_proba, multi_class='ovr')
            else:
                ood_aucroc = roc_auc_score(y_real_ood, y_pred_proba[:, 1])
            
            return max(0, min(ood_aucroc, 1))
            
        except Exception as e:
            print(f"计算OOD AUCROC时出错: {e}")
            return 0.5

    def evaluate_distribution_metrics(self):
        """评估分布相似性指标：WD/JSD和卡方检验"""
        print("开始分布相似性评估...")
        
        X_real = self.X_train_real.values
        
        for name, synth_data in self.synthetic_df.items():
            if synth_data.empty:
                print(f"跳过空的合成数据集: {name}")
                continue
                
            print(f"评估 {name} 的分布相似性...")
            X_synth = synth_data.drop(self.target_column, axis=1).values
            
            # 计算WD/JSD和卡方检验
            wd_score = self._calculate_wasserstein_distance(X_real, X_synth)
            jsd_score = self._calculate_js_divergence(X_real, X_synth)
            chi2_pvalue = self._calculate_chi_square_test(X_real, X_synth)
            
            # 保存分布指标结果
            if name not in self.evaluation_results:
                self.evaluation_results[name] = {}
                
            self.evaluation_results[name]["distribution_metrics"] = {
                "wasserstein_distance": wd_score,      # 越小越好
                "js_divergence": jsd_score,           # 越小越好  
                "chi_square_pvalue": chi2_pvalue      # 越大越好
            }
        
        print("分布相似性评估完成")

    def evaluate_quality(self):
        """评估合成数据质量"""
        print("开始质量评估...")
        
        X_real = self.X_train_real.values
        
        for name, synth_data in self.synthetic_df.items():
            if synth_data.empty:
                continue
                
            print(f"评估 {name} 的质量...")
            X_synth = synth_data.drop(self.target_column, axis=1).values
            
            alpha_p = self._calculate_alpha_precision(X_real, X_synth)
            beta_r = self._calculate_beta_recall(X_real, X_synth)
            auth = self._calculate_authenticity(X_real, X_synth, n_runs=3)
            
            quality_score = (alpha_p + beta_r + auth) / 3
            
            if name not in self.evaluation_results:
                self.evaluation_results[name] = {}
                
            self.evaluation_results[name]["quality_components"] = {
                "alpha_precision": alpha_p,
                "beta_recall": beta_r,
                "authenticity": auth
            }
            self.evaluation_results[name]["quality_score"] = quality_score
        
        print("质量评估完成")

    def evaluate_detection(self):
        """评估可检测性"""
        print("开始可检测性评估...")
        
        X_real = self.X_train_real.values
        
        for name, synth_data in self.synthetic_df.items():
            if synth_data.empty or name not in self.evaluation_results:
                continue
                
            print(f"评估 {name} 的可检测性...")
            X_synth = synth_data.drop(self.target_column, axis=1).values
            
            detection_score = self._calculate_detection_aucroc(X_real, X_synth)
            self.evaluation_results[name]["detection_score"] = detection_score
        
        print("可检测性评估完成")

    def evaluate_ood_performance(self):
        """评估OOD AUCROC"""
        print("开始OOD性能评估...")
        
        X_real = self.X_train_real.values
        y_real = self.y_train_real.values
        
        for name, synth_data in self.synthetic_df.items():
            if synth_data.empty or name not in self.evaluation_results:
                continue
                
            print(f"评估 {name} 的OOD性能...")
            X_synth = synth_data.drop(self.target_column, axis=1).values
            
            ood_aucroc = self._calculate_ood_aucroc(X_real, X_synth, y_real)
            self.evaluation_results[name]["ood_aucroc"] = ood_aucroc
        
        print("OOD性能评估完成")

    def calculate_sdis(self):
        """计算SDIS评分"""
        print("计算SDIS评分...")
        
        for name in self.synthetic_df.keys():
            if name not in self.evaluation_results or self.synthetic_df[name].empty:
                continue
                
            quality = self.evaluation_results[name].get("quality_score", 0)
            detection = self.evaluation_results[name].get("detection_score", 1)
            ood_aucroc = self.evaluation_results[name].get("ood_aucroc", 0)
            
            sdis = (quality + ood_aucroc + (1 - detection)) / 3
            self.evaluation_results[name]["sdis"] = sdis
        
        print("SDIS评分计算完成")

    def run_complete_evaluation(self):
        """运行完整的评估流程"""
        self.evaluate_distribution_metrics()
        self.evaluate_quality()
        self.evaluate_detection()
        self.evaluate_ood_performance()
        self.calculate_sdis()
        return self.evaluation_results

    def visualize_results(self):
        """可视化评估结果"""
        if not self.evaluation_results:
            print("请先运行评估")
            return
        
        tools = [name for name in self.synthetic_df if name in self.evaluation_results]
        
        if not tools:
            print("没有有效的评估结果")
            return
        
        # 1. 主要指标对比图
        self._plot_main_metrics(tools)
        
        # 2. 分布相似性指标
        self._plot_distribution_metrics(tools)
        
        # 3. 质量组成分析
        self._plot_quality_components(tools)
        
        # 4. 综合对比
        self._plot_comprehensive_comparison(tools)

    def _plot_main_metrics(self, tools):
        """绘制主要指标对比图"""
        metrics_data = []
        for name in tools:
            results = self.evaluation_results[name]
            metrics_data.append({
                'Tool': name,
                '质量': results.get('quality_score', 0),
                '可检测性': results.get('detection_score', 1),
                'OOD AUCROC': results.get('ood_aucroc', 0),
                'SDIS': results.get('sdis', 0)
            })
        
        df = pd.DataFrame(metrics_data)
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('合成数据评估主要指标', fontsize=16, fontweight='bold')
        
        metrics_config = [
            ('质量', 'skyblue', '越高越好'),
            ('可检测性', 'lightcoral', '越低越好'),
            ('OOD AUCROC', 'lightgreen', '越高越好'),
            ('SDIS', 'gold', '越高越好')
        ]
        
        for idx, (metric, color, desc) in enumerate(metrics_config):
            ax = axes[idx//2, idx%2]
            bars = ax.bar(df['Tool'], df[metric], color=color, alpha=0.7)
            ax.set_title(f'{metric} ({desc})')
            ax.set_ylabel('评分')
            ax.tick_params(axis='x', rotation=45)
            
            # 添加数值标签
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                       f'{height:.3f}', ha='center', va='bottom', fontsize=8)
        
        plt.tight_layout()
        plt.show()

    def _plot_distribution_metrics(self, tools):
        """绘制分布相似性指标"""
        distribution_data = []
        for name in tools:
            dist_metrics = self.evaluation_results[name].get('distribution_metrics', {})
            distribution_data.append({
                'Tool': name,
                'WD': dist_metrics.get('wasserstein_distance', 1),
                'JSD': dist_metrics.get('js_divergence', 1),
                '卡方检验p值': dist_metrics.get('chi_square_pvalue', 0)
            })
        
        dist_df = pd.DataFrame(distribution_data)
        
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        fig.suptitle('分布相似性指标对比', fontsize=16, fontweight='bold')
        
        # WD - 越小越好
        axes[0].bar(dist_df['Tool'], dist_df['WD'], color='lightblue', alpha=0.7)
        axes[0].set_title('Wasserstein距离 (WD)\n越小越好')
        axes[0].set_ylabel('距离')
        axes[0].tick_params(axis='x', rotation=45)
        
        # JSD - 越小越好
        axes[1].bar(dist_df['Tool'], dist_df['JSD'], color='lightgreen', alpha=0.7)
        axes[1].set_title('Jensen-Shannon散度 (JSD)\n越小越好')
        axes[1].set_ylabel('散度')
        axes[1].tick_params(axis='x', rotation=45)
        
        # 卡方检验p值 - 越大越好
        axes[2].bar(dist_df['Tool'], dist_df['卡方检验p值'], color='lightcoral', alpha=0.7)
        axes[2].set_title('卡方检验p值\n越大越好')
        axes[2].set_ylabel('p值')
        axes[2].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.show()
        
        # 分布指标热力图
        plt.figure(figsize=(10, 6))
        heatmap_data = dist_df.set_index('Tool')
        sns.heatmap(heatmap_data.T, annot=True, cmap='RdYlGn_r', center=0.5, 
                   cbar_kws={'label': '指标值'}, fmt='.3f')
        plt.title('分布相似性指标热力图')
        plt.tight_layout()
        plt.show()

    def _plot_quality_components(self, tools):
        """绘制质量组成分析"""
        quality_components_data = []
        for name in tools:
            components = self.evaluation_results[name].get('quality_components', {})
            quality_components_data.append({
                'Tool': name,
                'α-Precision': components.get('alpha_precision', 0),
                'β-Recall': components.get('beta_recall', 0),
                '真实性': components.get('authenticity', 0)
            })
        
        qc_df = pd.DataFrame(quality_components_data)
        qc_df_melted = qc_df.melt(id_vars=['Tool'], var_name='Component', value_name='Score')
        
        plt.figure(figsize=(12, 6))
        sns.barplot(x='Tool', y='Score', hue='Component', data=qc_df_melted)
        plt.title('质量指标组成分析')
        plt.ylabel('评分')
        plt.xticks(rotation=45)
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.tight_layout()
        plt.show()

    def _plot_comprehensive_comparison(self, tools):
        """绘制综合对比图"""
        # SDIS排名
        sdis_scores = {}
        for name in tools:
            sdis_scores[name] = self.evaluation_results[name].get('sdis', 0)
        
        sorted_scores = sorted(sdis_scores.items(), key=lambda x: x[1], reverse=True)
        
        plt.figure(figsize=(10, 6))
        tools_sorted = [item[0] for item in sorted_scores]
        scores_sorted = [item[1] for item in sorted_scores]
        
        bars = plt.bar(tools_sorted, scores_sorted, 
                      color=plt.cm.viridis(np.linspace(0, 1, len(tools_sorted))))
        
        for bar, value in zip(bars, scores_sorted):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{value:.3f}', ha='center', va='bottom', fontweight='bold')
        
        plt.title('SDIS综合评分最终排名')
        plt.ylabel('SDIS评分')
        plt.ylim(0, 1.1)
        plt.xticks(rotation=45)
        plt.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        plt.show()

    def print_detailed_results(self):
        """打印详细评估结果"""
        print("\n" + "="*80)
        print("详细评估结果")
        print("="*80)
        
        for name in self.synthetic_df:
            if name not in self.evaluation_results:
                continue
                
            results = self.evaluation_results[name]
            print(f"\n{name}:")
            print("-" * 40)
            
            # 分布指标
            if "distribution_metrics" in results:
                print("分布相似性指标:")
                dist_metrics = results["distribution_metrics"]
                print(f"  Wasserstein距离: {dist_metrics.get('wasserstein_distance', 0):.4f} (越小越好)")
                print(f"  JS散度: {dist_metrics.get('js_divergence', 0):.4f} (越小越好)")
                print(f"  卡方检验p值: {dist_metrics.get('chi_square_pvalue', 0):.4f} (越大越好)")
            
            # 质量指标
            if "quality_components" in results:
                print("质量组成:")
                for component, score in results["quality_components"].items():
                    print(f"  {component}: {score:.4f}")
                print(f"  综合质量: {results.get('quality_score', 0):.4f}")
            
            # 其他指标
            print(f"可检测性: {results.get('detection_score', 1):.4f} (越低越好)")
            print(f"OOD AUCROC: {results.get('ood_aucroc', 0):.4f} (越高越好)")
            print(f"SDIS评分: {results.get('sdis', 0):.4f} (越高越好)")


# 使用示例
if __name__ == "__main__":
    # 配置文件路径
    TRAIN_DATA_PATH = "data/muti_train.csv"
    TEST_DATA_PATH = "data/muti_test.csv"
    SYNTHETIC_DATA_PATHS = {
        "DistilGPT2": "data/multi_syn_middle_padding.csv",
        "CTAB": "data/IVIG_fake_0.csv",
        "WGan-GP": "data/generated_combined_data.csv",
        "Diffusion": "data/diffusion_generated_combined_data.csv"
    }
    TARGET_COLUMN = "IVIG"
    
    try:
        # 创建评估器并运行评估
        evaluator = EnhancedSyntheticDataEvaluator(TRAIN_DATA_PATH, TEST_DATA_PATH, SYNTHETIC_DATA_PATHS, TARGET_COLUMN)
        results = evaluator.run_complete_evaluation()
        
        # 可视化结果
        evaluator.visualize_results()
        
        # 打印详细结果
        evaluator.print_detailed_results()
        
        # 打印最终排名
        print("\n" + "="*50)
        print("最终SDIS评分排名")
        print("="*50)
        sdis_scores = {}
        for name in SYNTHETIC_DATA_PATHS:
            if name in results and "sdis" in results[name]:
                sdis_scores[name] = results[name]["sdis"]
        
        sorted_scores = sorted(sdis_scores.items(), key=lambda x: x[1], reverse=True)
        for rank, (name, score) in enumerate(sorted_scores, 1):
            print(f"{rank}. {name}: {score:.4f}")
            
    except Exception as e:
        print(f"评估过程中出错: {e}")
        import traceback
        traceback.print_exc()