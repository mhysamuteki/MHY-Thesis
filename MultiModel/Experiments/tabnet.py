import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, roc_auc_score, accuracy_score, confusion_matrix
from pytorch_tabnet.tab_model import TabNetClassifier
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')

# ==================== 配置参数 ====================
class Config:
    # 数据参数
    table_dim = 51
    num_classes = 2  # 二分类任务
    
    # 路径配置
    train_table_path = 'output_csv/muti_train.csv'  
    test_table_path = 'output_csv/muti_test.csv'
    
    # TabNet 参数
    n_d = 8              # 决策预测维度
    n_a = 8              # 注意力嵌入维度
    n_steps = 3          # 决策步骤数
    gamma = 1.3          # 松弛系数
    lambda_sparse = 1e-3 # 稀疏性正则化系数
    
    # 训练参数
    batch_size = 32
    max_epochs = 100
    patience = 10        # 早停耐心值
    virtual_batch_size = 16  # 虚拟批大小

# ==================== 特征定义 ====================
NUMERIC_FEATURES = ["Cl", "IVIGDay", "LDH", "HGB1", "MPV1", "HCT1", "PLT1", "GLB", "WBC1", "Lym1",
        "K", "Ca", "DBIL", "RDW-CV1", "RBC1", "ANC1", "P", "PDW1", "ALT", "PCT1",
        "RDW-SD1", "r-GT", "AST", "ALB", "FeverDay", "Mg", "Age", "TB", "LabTestDay",
        "Cr", "CRP1", "Na", "UN", "P-LCR1", "ESR1", "IDIL"]

CATEGORICAL_FEATURES_WITH_VOCABULARY = {    
    "Sex": [0,1], "Conj": [0,1], "Lips": [0,1], "Limbs": [0,1], "Rash": [0,1], 
    "Lymph": [0,1], "DigeSys": [0,1], "NervSys": [0,1], "RespSys": [0,1],
    "MuscSys": [0,1], "ecg_is_abnormal": [0,1], "Sinus Tachycardia": [0,1], 
    "sinus arrhythmia": [0,1], "Abnormal T Waves": [0,1], "Conduction block": [0,1]}

FEATURE_NAMES = NUMERIC_FEATURES + list(CATEGORICAL_FEATURES_WITH_VOCABULARY.keys())
TARGET_FEATURE_NAME = "IVIG"

# ==================== 数据预处理 ====================
def preprocess_data(train_df, test_df):
    """预处理数据"""
    # 复制数据避免修改原始数据
    train_df = train_df.copy()
    test_df = test_df.copy()
    
    # 处理缺失值
    for df in [train_df, test_df]:
        # 数值特征用中位数填充
        for col in NUMERIC_FEATURES:
            if col in df.columns:
                df[col] = df[col].fillna(df[col].median())
        # 类别特征用众数填充
        for col in CATEGORICAL_FEATURES_WITH_VOCABULARY.keys():
            if col in df.columns:
                df[col] = df[col].fillna(df[col].mode()[0] if not df[col].mode().empty else 0)
    
    # 确保所有类别特征都是整数类型
    for col in CATEGORICAL_FEATURES_WITH_VOCABULARY.keys():
        if col in train_df.columns:
            train_df[col] = train_df[col].astype(int)
            test_df[col] = test_df[col].astype(int)
    
    return train_df, test_df

def prepare_features(train_df, test_df):
    """准备特征矩阵和目标向量"""
    # 选择特征列
    X_train = train_df[FEATURE_NAMES].values
    X_test = test_df[FEATURE_NAMES].values
    
    # 目标变量
    y_train = train_df[TARGET_FEATURE_NAME].values
    y_test = test_df[TARGET_FEATURE_NAME].values
    
    return X_train, X_test, y_train, y_test

# ==================== 评估指标 ====================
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

# ==================== 训练函数 ====================
def train():
    # 加载数据
    train_df = pd.read_csv(Config.train_table_path)
    test_df = pd.read_csv(Config.test_table_path)
    
    print(f"训练集大小: {len(train_df)}")
    print(f"测试集大小: {len(test_df)}")
    print(f"特征数量: {len(FEATURE_NAMES)}")
    
    # 数据预处理
    train_df, test_df = preprocess_data(train_df, test_df)
    
    # 准备特征
    X_train, X_test, y_train, y_test = prepare_features(train_df, test_df)
    
    print(f"训练集特征形状: {X_train.shape}")
    print(f"测试集特征形状: {X_test.shape}")
    print(f"类别分布 - 训练集: {np.bincount(y_train)}, 测试集: {np.bincount(y_test)}")
    
    # 初始化TabNet模型
    tabnet_model = TabNetClassifier(
        n_d=Config.n_d,
        n_a=Config.n_a,
        n_steps=Config.n_steps,
        gamma=Config.gamma,
        lambda_sparse=Config.lambda_sparse,
        optimizer_fn=torch.optim.Adam,
        optimizer_params=dict(lr=2e-2, weight_decay=1e-5),
        mask_type='entmax',  # 使用entmax获得更稀疏的注意力
        scheduler_params={"step_size": 10, "gamma": 0.9},
        scheduler_fn=torch.optim.lr_scheduler.StepLR,
        epsilon=1e-15,
        seed=42
    )
    
    # 训练模型
    print("开始训练TabNet模型...")
    
    tabnet_model.fit(
        X_train=X_train,
        y_train=y_train,
        eval_set=[(X_test, y_test)],
        eval_name=['test'],
        eval_metric=['auc'],
        max_epochs=Config.max_epochs,
        patience=Config.patience,
        batch_size=Config.batch_size,
        virtual_batch_size=Config.virtual_batch_size,
        num_workers=0,
        drop_last=False,
        weights=1  # 可以设置为'balanced'来自动处理类别不平衡，或手动设置权重
    )
    
    # 预测
    y_pred_prob = tabnet_model.predict_proba(X_test)[:, 1]
    
    # 计算指标
    metrics = calculate_metrics(y_test, y_pred_prob)
    
    # 输出结果
    print("\n" + "="*50)
    print("TabNet 模型最终结果")
    print("="*50)
    print(f"AUC: {metrics['auc']:.4f}")
    print(f"准确率: {metrics['accuracy']:.4f}")
    print(f"敏感度: {metrics['sensitivity']:.4f}")
    print(f"特异度: {metrics['specificity']:.4f}")
    print(f"最优阈值: {metrics['optimal_threshold']:.4f}")
    
    # 特征重要性
    feature_importance = tabnet_model.feature_importances_
    feature_importance_df = pd.DataFrame({
        'feature': FEATURE_NAMES,
        'importance': feature_importance
    }).sort_values('importance', ascending=False)
    
    print("\nTop 10 重要特征:")
    print(feature_importance_df.head(10))
    
    # 保存模型
    tabnet_model.save_model('tabnet_model')
    print("\n模型已保存为 'tabnet_model.zip'")
    
    # 绘制训练曲线
    try:
        import matplotlib.pyplot as plt
        
        # 训练历史
        history = tabnet_model.history
        if 'train_auc' in history and 'test_auc' in history:
            plt.figure(figsize=(10, 6))
            plt.plot(history['train_auc'], label='Train AUC')
            plt.plot(history['test_auc'], label='Test AUC')
            plt.title('TabNet Training History')
            plt.xlabel('Epoch')
            plt.ylabel('AUC')
            plt.legend()
            plt.grid(True)
            plt.savefig('tabnet_training_history.png', dpi=300, bbox_inches='tight')
            plt.show()
    except ImportError:
        print("Matplotlib未安装，跳过绘图")
    
    return tabnet_model, metrics

# ==================== 模型解释 ====================
def explain_model(model, X_test, feature_names, sample_idx=0):
    """解释模型预测"""
    try:
        # 获取局部特征重要性
        local_explanations, masks = model.explain(X_test)
        
        print(f"\n样本 {sample_idx} 的局部特征重要性:")
        explanation_df = pd.DataFrame({
            'feature': feature_names,
            'importance': local_explanations[sample_idx]
        }).sort_values('importance', ascending=False)
        
        print(explanation_df.head(10))
        
        return local_explanations, masks
    except Exception as e:
        print(f"模型解释失败: {e}")
        return None, None

if __name__ == "__main__":
    # 训练模型
    model, metrics = train()
    
    # 加载测试数据进行解释
    test_df = pd.read_csv(Config.test_table_path)
    test_df, _ = preprocess_data(test_df, test_df)
    X_test, _, y_test, _ = prepare_features(test_df, test_df)
    
    # 解释第一个测试样本
    explain_model(model, X_test, FEATURE_NAMES)