import torch

class Config:
    # 数据参数
    table_dim = 51
    num_classes = 2  # 二分类任务
    
    # 路径配置
    train_image_dir = 'G:/projects/muti-model/train'
    test_image_dir = 'G:/projects/muti-model/test'
    train_table_path = 'G:/projects/muti-model/output_csv/muti_train_img.csv'  
    test_table_path = 'G:/projects/muti-model/output_csv/muti_test_img.csv'
    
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
    swin_embed_dim = 128
    swin_depths = [2, 2, 6, 2]
    swin_num_heads = [4, 8, 16, 32]
    swin_window_size = 7
    swin_drop_rate = 0.1
    
    # 模型参数
    dim = 256  # 统一特征维度
    table_depth = 4  # 表格Transformer层数
    fusion_depth = 2  # 融合层数
    heads = 8  # 注意力头数
    dropout = 0.1
    
    # ECG Transformer参数
    ecg_num_heads = 8      # 注意力头数
    ecg_hidden_dim = 512   # Transformer隐藏层维度
    ecg_transformer_layers = 4  # Transformer层数
    
    # 训练参数
    batch_size = 4  # Swin需要更小的batch size
    epochs = 100
    lr = 5e-5  # Swin需要更小的学习率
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

    #FEATURE_NAMES = ["Cl", "IVIGDay", "Lym1", "RDW-CV1", 
    #                 "r-GT", "FeverDay", "LabTestDay","HCT1","Lips","ecg_is_abnormal","Sinus Tachycardia","Rash","CRP1","Limbs","Conj","PDW1","ESR1"]
    
    TARGET_FEATURE_NAME = "IVIG"

