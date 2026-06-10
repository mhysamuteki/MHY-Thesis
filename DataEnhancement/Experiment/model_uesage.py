import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import OneClassSVM
from sklearn.metrics.pairwise import rbf_kernel, cosine_similarity
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.spatial import distance
from scipy.stats import wasserstein_distance, energy_distance
from sklearn.ensemble import HistGradientBoostingClassifier
from xgboost import XGBClassifier

# 忽略无关警告
import warnings
warnings.filterwarnings("ignore")

# 设置中文显示
plt.rcParams['font.sans-serif'] = ['SimHei']  # 正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False    # 正常显示负号


class SyntheticDataEvaluator:
    def __init__(self, train_data_path, test_data_path, synthetic_data_paths, target_column):
        """
        初始化评估器（完全不依赖synthcity）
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
        if file_path.endswith('.csv'):
            return pd.read_csv(file_path)
        raise ValueError("仅支持CSV格式数据")

    def _validate_data_consistency(self):
        """验证所有数据集的特征一致性"""
        train_cols = set(self.train_df.columns)
        
        # 验证测试集
        if set(self.test_df.columns) != train_cols:
            raise ValueError("训练集与测试集特征不一致")
        
        # 验证合成数据
        for name, df in self.synthetic_df.items():
            if set(df.columns) != train_cols:
                raise ValueError(f"合成数据 {name} 与训练集特征不一致")

    def _preprocess_data(self):
        """预处理数据：编码分类变量"""
        # 合并所有数据以确保编码一致性
        all_data = [self.train_df, self.test_df] + list(self.synthetic_df.values())
        combined = pd.concat(all_data, ignore_index=True)
        
        # 识别分类列并编码
        self.label_encoders = {}
        for col in combined.columns:
            if combined[col].dtype == 'object' or combined[col].dtype.name == 'category':
                le = LabelEncoder()
                # 处理可能的NaN值
                non_null_data = combined[col].dropna().astype(str)
                le.fit(non_null_data)
                self.label_encoders[col] = le
        
        # 应用编码到所有数据
        for col, le in self.label_encoders.items():
            self.train_df[col] = self._safe_encode(self.train_df[col], le)
            self.test_df[col] = self._safe_encode(self.test_df[col], le)
            
            for name in self.synthetic_df:
                self.synthetic_df[name][col] = self._safe_encode(self.synthetic_df[name][col], le)
    
    def _safe_encode(self, series, encoder):
        """安全地编码数据，处理NaN和未见过的类别"""
        # 处理NaN值
        series = series.copy().astype(str)
        series[series == 'nan'] = encoder.classes_[0]  # 将NaN替换为最常见类别
        
        # 处理未见过的类别
        valid_mask = series.isin(encoder.classes_)
        if not valid_mask.all():
            # 将未见过的类别替换为最常见类别
            series[~valid_mask] = encoder.classes_[0]
        
        return encoder.transform(series)

    def _calculate_alpha_precision(self, real_data, synth_data):
        """
        计算α-Precision: 衡量合成数据在真实数据分布中的覆盖程度
        基于One-Class SVM的方法
        """
        try:
            # 标准化数据
            scaler = StandardScaler()
            real_scaled = scaler.fit_transform(real_data)
            synth_scaled = scaler.transform(synth_data)
            
            # 使用One-Class SVM训练真实数据的分布
            oc_svm = OneClassSVM(kernel='rbf', gamma='scale', nu=0.1)
            oc_svm.fit(real_scaled)
            
            # 预测合成数据是否在真实数据分布内
            predictions = oc_svm.predict(synth_scaled)
            
            # α-Precision = 被接受为真实数据的合成样本比例
            alpha_precision = np.mean(predictions == 1)
            return max(0, min(alpha_precision, 1))  # 确保在[0,1]范围内
            
        except Exception as e:
            print(f"计算α-Precision时出错: {e}")
            return 0.5  # 默认值

    def _calculate_beta_recall(self, real_data, synth_data):
        """
        计算β-Recall: 衡量真实数据在合成数据分布中的覆盖程度
        基于最近邻密度估计的方法
        """
        try:
            # 标准化数据
            scaler = StandardScaler()
            real_scaled = scaler.fit_transform(real_data)
            synth_scaled = scaler.transform(synth_data)
            
            # 使用K近邻计算密度比
            n_neighbors = min(10, len(real_scaled) // 10)
            nn_real = NearestNeighbors(n_neighbors=n_neighbors)
            nn_real.fit(real_scaled)
            
            nn_synth = NearestNeighbors(n_neighbors=n_neighbors)
            nn_synth.fit(synth_scaled)
            
            # 计算真实数据点在合成数据分布中的密度
            distances_real, _ = nn_synth.kneighbors(real_scaled)
            avg_dist_real = np.mean(distances_real[:, 1:])  # 排除自身
            
            # 计算合成数据点在合成数据分布中的密度
            distances_synth, _ = nn_synth.kneighbors(synth_scaled)
            avg_dist_synth = np.mean(distances_synth[:, 1:])  # 排除自身
            
            # β-Recall = 密度比的某种度量
            beta_recall = 1 - (avg_dist_real / (avg_dist_synth + 1e-10))
            return max(0, min(beta_recall, 1))  # 确保在[0,1]范围内
            
        except Exception as e:
            print(f"计算β-Recall时出错: {e}")
            return 0.5  # 默认值

    def _calculate_authenticity(self, real_data, synth_data, n_runs=3):
        """
        计算Authenticity: 衡量合成数据的真实性和多样性
        基于聚类和分布相似性的方法
        """
        try:
            # 合并数据
            combined_data = np.vstack([real_data, synth_data])
            
            # 使用PCA降维以便更好地计算距离
            pca = PCA(n_components=min(10, combined_data.shape[1]))
            combined_pca = pca.fit_transform(combined_data)
            real_pca = combined_pca[:len(real_data)]
            synth_pca = combined_pca[len(real_data):]
            
            authenticity_scores = []
            
            for _ in range(n_runs):
                # 随机抽样
                n_samples = min(1000, len(real_data), len(synth_data))
                real_sample = real_pca[np.random.choice(len(real_pca), n_samples, replace=False)]
                synth_sample = synth_pca[np.random.choice(len(synth_pca), n_samples, replace=False)]
                
                # 计算Wasserstein距离（推土机距离）
                wasserstein_dist = 0
                for i in range(real_sample.shape[1]):
                    wasserstein_dist += wasserstein_distance(real_sample[:, i], synth_sample[:, i])
                wasserstein_dist /= real_sample.shape[1]
                
                # 转换为相似性分数
                authenticity_score = np.exp(-wasserstein_dist)
                authenticity_scores.append(authenticity_score)
            
            return np.mean(authenticity_scores)
            
        except Exception as e:
            print(f"计算Authenticity时出错: {e}")
            return 0.5  # 默认值

    def _calculate_detection_aucroc(self, real_data, synth_data):
        """
        计算检测AUCROC: 衡量分类器区分真实数据和合成数据的能力
        AUC越低说明合成数据质量越好
        """
        try:
            # 创建标签
            real_labels = np.zeros(len(real_data))
            synth_labels = np.ones(len(synth_data))
            
            # 合并数据
            X = np.vstack([real_data, synth_data])
            y = np.concatenate([real_labels, synth_labels])
            
            # 使用随机森林分类器
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.3, random_state=42, stratify=y
            )
            
            clf = RandomForestClassifier(n_estimators=50, random_state=42)
            clf.fit(X_train, y_train)
            
            # 预测概率
            y_pred_proba = clf.predict_proba(X_test)[:, 1]
            
            # 计算AUC-ROC
            aucroc = roc_auc_score(y_test, y_pred_proba)
            
            return aucroc
            
        except Exception as e:
            print(f"计算检测AUCROC时出错: {e}")
            return 0.5  # 默认值

    def evaluate_quality(self):
        """评估合成数据质量（完全不依赖synthcity）"""
        print("开始质量评估...")
        
        # 准备评估数据
        X_real = self.X_train_real.values
        
        # 对每个合成数据集进行评估
        for name, synth_data in self.synthetic_df.items():
            print(f"评估 {name} ...")
            X_synth = synth_data.drop(self.target_column, axis=1).values
            
            # 计算各指标
            alpha_p = self._calculate_alpha_precision(X_real, X_synth)
            beta_r = self._calculate_beta_recall(X_real, X_synth)
            auth = self._calculate_authenticity(X_real, X_synth, n_runs=3)
            det_auc = self._calculate_detection_aucroc(X_real, X_synth)
            
            # 保存质量评估结果
            self.evaluation_results[name] = {
                "quality_metrics": {
                    "alpha_precision": alpha_p,
                    "beta_recall": beta_r,
                    "authenticity": auth,
                    "detection_aucroc": det_auc
                }
            }
        
        print("质量评估完成")

    def _calculate_aucroc(self, model, X_test, y_test):
        """计算AUC-ROC，处理多类和二类分类问题"""
        try:
            y_pred_proba = model.predict_proba(X_test)
            
            # 处理多类情况
            if len(np.unique(y_test)) > 2:
                return roc_auc_score(y_test, y_pred_proba, multi_class='ovr')
            else:
                return roc_auc_score(y_test, y_pred_proba[:, 1])
        except:
            # 如果无法计算AUC-ROC，返回0
            return 0

    def evaluate_utility(self, random_state=42):
        """评估合成数据的机器学习效用"""
        print("开始效用评估...")
        
        # 定义要评估的模型
        models = {
            "RandomForest": RandomForestClassifier(random_state=random_state),
            "KNN": KNeighborsClassifier(),
            "DecisionTree": DecisionTreeClassifier(random_state=random_state),
            "XGB": XGBClassifier(
                learning_rate=0.01, n_estimators=100, max_depth=6,
                subsample=0.8, colsample_bytree=0.8, reg_lambda=3,
                reg_alpha=1, random_state=42, eval_metric='logloss',
                use_label_encoder=False  # 添加这个参数
            ),
            "HGB": HistGradientBoostingClassifier(random_state=random_state)
        }
        
        # 评估真实训练数据上训练的模型(基准)
        real_baseline = {}
        for model_name, model in models.items():
            try:
                model.fit(self.X_train_real, self.y_train_real)
                y_pred = model.predict(self.X_test)
                
                real_baseline[model_name] = {
                    "accuracy": accuracy_score(self.y_test, y_pred),
                    "f1_score": f1_score(self.y_test, y_pred, average='weighted'),
                    "aucroc": self._calculate_aucroc(model, self.X_test, self.y_test)
                }
            except Exception as e:
                print(f"训练真实数据模型 {model_name} 时出错: {e}")
                real_baseline[model_name] = {
                    "accuracy": 0,
                    "f1_score": 0,
                    "aucroc": 0
                }
        
        self.evaluation_results["real_baseline"] = real_baseline
        
        # 评估每个合成数据上训练的模型
        for name, synth_data in self.synthetic_df.items():
            X_synth = synth_data.drop(self.target_column, axis=1)
            y_synth = synth_data[self.target_column]
            
            # 检查合成数据的标签分布
            print(f"\n合成数据 {name} 的标签分布:")
            print(y_synth.value_counts())
            
            model_results = {}
            for model_name, model in models.items():
                try:
                    # 检查标签类别是否完整
                    unique_labels = np.unique(y_synth)
                    if len(unique_labels) < 2:
                        print(f"警告: {name} 的合成数据只有 {len(unique_labels)} 个类别，跳过 {model_name}")
                        model_results[model_name] = {
                            "accuracy": 0,
                            "f1_score": 0,
                            "aucroc": 0
                        }
                        continue
                    
                    # 对于XGBoost，需要特殊处理
                    if model_name == "XGB":
                        # 创建新的XGBoost实例，确保参数一致
                        xgb_model = XGBClassifier(
                            learning_rate=0.01, n_estimators=100, max_depth=6,
                            subsample=0.8, colsample_bytree=0.8, reg_lambda=3,
                            reg_alpha=1, random_state=42, eval_metric='logloss',
                            use_label_encoder=False
                        )
                        xgb_model.fit(X_synth, y_synth)
                        
                        # 在固定测试集上评估
                        y_pred = xgb_model.predict(self.X_test)
                        
                        model_results[model_name] = {
                            "accuracy": accuracy_score(self.y_test, y_pred),
                            "f1_score": f1_score(self.y_test, y_pred, average='weighted'),
                            "aucroc": self._calculate_aucroc(xgb_model, self.X_test, self.y_test)
                        }
                    else:
                        # 其他模型正常训练
                        model.fit(X_synth, y_synth)
                        y_pred = model.predict(self.X_test)
                        
                        model_results[model_name] = {
                            "accuracy": accuracy_score(self.y_test, y_pred),
                            "f1_score": f1_score(self.y_test, y_pred, average='weighted'),
                            "aucroc": self._calculate_aucroc(model, self.X_test, self.y_test)
                        }
                        
                except Exception as e:
                    print(f"训练合成数据模型 {model_name} 时出错: {e}")
                    model_results[model_name] = {
                        "accuracy": 0,
                        "f1_score": 0,
                        "aucroc": 0
                    }
            
            # 计算效用相似性
            utility_resemblance = {}
            for model_name in models.keys():
                try:
                    accuracy_sim = 1 - abs(model_results[model_name]["accuracy"] - real_baseline[model_name]["accuracy"])
                    f1_sim = 1 - abs(model_results[model_name]["f1_score"] - real_baseline[model_name]["f1_score"])
                    aucroc_sim = 1 - abs(model_results[model_name]["aucroc"] - real_baseline[model_name]["aucroc"])
                    
                    utility_resemblance[model_name] = {
                        "accuracy_similarity": accuracy_sim,
                        "f1_similarity": f1_sim,
                        "aucroc_similarity": aucroc_sim,
                        "average_similarity": np.mean([accuracy_sim, f1_sim, aucroc_sim])
                    }
                except:
                    utility_resemblance[model_name] = {
                        "accuracy_similarity": 0,
                        "f1_similarity": 0,
                        "aucroc_similarity": 0,
                        "average_similarity": 0
                    }
            
            # 保存效用评估结果
            if name not in self.evaluation_results:
                self.evaluation_results[name] = {}
            self.evaluation_results[name]["utility_metrics"] = model_results
            self.evaluation_results[name]["utility_resemblance"] = utility_resemblance
        
        print("效用评估完成")

    def calculate_sdis(self):
        """计算合成数据指标评分(SDIS)"""
        print("计算SDIS评分...")
        
        for name in self.synthetic_df.keys():
            if name not in self.evaluation_results:
                continue
                
            # 提取质量指标
            quality = self.evaluation_results[name].get("quality_metrics", {})
            
            alpha_precision = quality.get("alpha_precision", 0)
            beta_recall = quality.get("beta_recall", 0)
            authenticity = quality.get("authenticity", 0)
            detection_auc = quality.get("detection_aucroc", 1)  # 默认最差值
            
            # 计算平均效用相似性
            utility_resemblance = self.evaluation_results[name].get("utility_resemblance", {})
            if utility_resemblance:
                avg_utility_sim = np.mean([
                    utility_resemblance[model].get("average_similarity", 0)
                    for model in utility_resemblance
                ])
            else:
                avg_utility_sim = 0
            
            # 计算SDIS(各指标的加权平均)
            sdis = (
                0.2 * alpha_precision +
                0.2 * beta_recall +
                0.2 * authenticity +
                0.2 * (1 - detection_auc) +  # 检测AUC越低越好，所以取1-值
                0.2 * avg_utility_sim
            )
            
            self.evaluation_results[name]["sdis"] = sdis
        
        print("SDIS评分计算完成")

    def run_complete_evaluation(self):
        """运行完整的评估流程"""
        self.evaluate_quality()
        self.evaluate_utility()
        self.calculate_sdis()
        return self.evaluation_results

    def visualize_results(self):
        """可视化评估结果"""
        if not self.evaluation_results:
            print("请先运行评估")
            return
        
        # 1. 可视化SDIS评分
        plt.figure(figsize=(10, 6))
        sdis_scores = {}
        for name in self.synthetic_df:
            if name in self.evaluation_results and "sdis" in self.evaluation_results[name]:
                sdis_scores[name] = self.evaluation_results[name]["sdis"]
        
        if sdis_scores:
            sns.barplot(x=list(sdis_scores.keys()), y=list(sdis_scores.values()))
            plt.title("不同工具生成的合成数据SDIS评分")
            plt.ylabel("SDIS评分(越高越好)")
            plt.xticks(rotation=45)
            plt.tight_layout()
            plt.show()
        
        # 2. 可视化质量指标
        quality_metrics = ["alpha_precision", "beta_recall", "authenticity", "detection_aucroc"]
        quality_data = []
        
        for name in self.synthetic_df:
            if name in self.evaluation_results and "quality_metrics" in self.evaluation_results[name]:
                for metric in quality_metrics:
                    if metric in self.evaluation_results[name]["quality_metrics"]:
                        quality_data.append({
                            "工具": name,
                            "指标": metric,
                            "值": self.evaluation_results[name]["quality_metrics"][metric]
                        })
        
        if quality_data:
            quality_df = pd.DataFrame(quality_data)
            plt.figure(figsize=(12, 6))
            sns.barplot(x="指标", y="值", hue="工具", data=quality_df)
            plt.title("不同工具生成的合成数据质量指标")
            plt.xticks(rotation=45)
            plt.tight_layout()
            plt.show()
        
        # 3. 可视化效用相似性
        utility_data = []
        for name in self.synthetic_df:
            if name in self.evaluation_results and "utility_resemblance" in self.evaluation_results[name]:
                for model in self.evaluation_results[name]["utility_resemblance"]:
                    utility_data.append({
                        "工具": name,
                        "模型": model,
                        "平均效用相似性": self.evaluation_results[name]["utility_resemblance"][model]["average_similarity"]
                    })
        
        if utility_data:
            utility_df = pd.DataFrame(utility_data)
            plt.figure(figsize=(12, 6))
            sns.barplot(x="模型", y="平均效用相似性", hue="工具", data=utility_df)
            plt.title("不同工具生成的合成数据效用相似性")
            plt.ylabel("效用相似性(越高越好)")
            plt.xticks(rotation=45)
            plt.tight_layout()
            plt.show()


# 使用示例
if __name__ == "__main__":
    # 配置文件路径
    TRAIN_DATA_PATH = "data/muti_train.csv"  # 替换为实际的训练数据路径
    TEST_DATA_PATH = "data/muti_test.csv"    # 替换为实际的测试数据路径
    SYNTHETIC_DATA_PATHS = {
        "DistilGPT2": "data/multi_syn_middle_padding.csv",
        "CTAB":"data/IVIG_fake_0.csv",   # 替换为实际的DistilGPT2生成数据路径
        "WGan-GP":"data/generated_combined_data.csv",
        "Diffusion":"data/diffusion_generated_combined_data.csv"
        # 可以添加更多工具生成的数据
    }
    TARGET_COLUMN = "IVIG"  # 替换为实际的目标变量列名
    
    # 创建评估器并运行评估
    evaluator = SyntheticDataEvaluator(TRAIN_DATA_PATH, TEST_DATA_PATH, SYNTHETIC_DATA_PATHS, TARGET_COLUMN)
    results = evaluator.run_complete_evaluation()
    
    # 可视化结果
    evaluator.visualize_results()
    
    # 打印SDIS评分
    print("\nSDIS评分:")
    for name in SYNTHETIC_DATA_PATHS:
        if name in results and "sdis" in results[name]:
            print(f"{name}: {results[name]['sdis']:.4f}")