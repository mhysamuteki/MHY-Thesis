import uvicorn
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from pydantic import BaseModel
from sqlalchemy.orm import Session
from datetime import datetime, timedelta
from jose import JWTError, jwt
from passlib.context import CryptContext
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from PIL import Image
import io
import base64
import cv2
from typing import Dict, List, Optional, Any
import os
from collections import OrderedDict
from torchvision import transforms
import enum

from sqlalchemy import create_engine, Column, Integer, String, Float, Boolean, DateTime, Text, ForeignKey, Enum
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, relationship

SQLALCHEMY_DATABASE_URL = "sqlite:///./ecg_platform.db"

engine = create_engine(
    SQLALCHEMY_DATABASE_URL, 
    connect_args={"check_same_thread": False}
)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

class UserRole(str, enum.Enum):
    PATIENT = "patient"
    DOCTOR = "doctor"

class RiskLevel(str, enum.Enum):
    LOW = "low"
    MEDIUM = "medium" 
    HIGH = "high"

class User(Base):
    __tablename__ = "users"
    
    id = Column(Integer, primary_key=True, index=True)
    username = Column(String(50), unique=True, index=True)
    email = Column(String(100), unique=True, index=True)
    hashed_password = Column(String(255))
    role = Column(Enum(UserRole), default=UserRole.PATIENT)
    full_name = Column(String(100))
    created_at = Column(DateTime, default=datetime.utcnow)
    
    records = relationship("PatientRecord", back_populates="patient", foreign_keys="PatientRecord.patient_id")
    doctor_relationships = relationship("DoctorPatient", foreign_keys="DoctorPatient.doctor_id", back_populates="doctor")
    patient_relationships = relationship("DoctorPatient", foreign_keys="DoctorPatient.patient_id", back_populates="patient")

class DoctorPatient(Base):
    __tablename__ = "doctor_patient"
    
    id = Column(Integer, primary_key=True)
    doctor_id = Column(Integer, ForeignKey("users.id"))
    patient_id = Column(Integer, ForeignKey("users.id"))
    created_at = Column(DateTime, default=datetime.utcnow)
    
    doctor = relationship("User", foreign_keys=[doctor_id], back_populates="doctor_relationships")
    patient = relationship("User", foreign_keys=[patient_id], back_populates="patient_relationships")

class PatientRecord(Base):
    __tablename__ = "patient_records"
    
    id = Column(Integer, primary_key=True)
    patient_id = Column(Integer, ForeignKey("users.id"))
    table_data = Column(Text)  # JSON
    ecg_data = Column(Text, nullable=True)  # JSON
    has_ecg = Column(Boolean, default=False)
    prediction = Column(String(20))
    positive_probability = Column(Float)
    risk_level = Column(Enum(RiskLevel))
    attention_weights = Column(Text)  # JSON
    doctor_advice = Column(Text, nullable=True)
    auto_advice = Column(Text)
    reviewed = Column(Boolean, default=False)
    reviewed_by = Column(Integer, ForeignKey("users.id"), nullable=True)
    reviewed_at = Column(DateTime, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    
    patient = relationship("User", foreign_keys=[patient_id], back_populates="records")
    reviewer = relationship("User", foreign_keys=[reviewed_by])

Base.metadata.create_all(bind=engine)

class DashboardStats(BaseModel):
    total_patients: int = 0
    total_records: int = 0
    pending_reviews: int = 0

class RiskDistribution(BaseModel):
    low: int = 0
    medium: int = 0
    high: int = 0

class DoctorDashboardResponse(BaseModel):
    stats: DashboardStats
    risk_distribution: RiskDistribution

class PatientRecordResponse(BaseModel):
    risk_level: str
    probability: float
    auto_advice: str
    date: str

class PatientDashboardResponse(BaseModel):
    latest_record: Optional[PatientRecordResponse] = None
    stats: DashboardStats

class PatientRecordItem(BaseModel):
    id: int
    date: str
    risk_level: str
    probability: float
    auto_advice: str
    doctor_advice: Optional[str] = None
    reviewed: bool
    has_ecg: bool

class PatientListItem(BaseModel):
    id: int
    name: str
    latest_risk: str
    last_update: str
    pending_reviews: int

class UserResponse(BaseModel):
    id: int
    username: str
    email: str
    role: str
    full_name: str

class LoginResponse(BaseModel):
    access_token: str
    token_type: str
    user: UserResponse

class RegisterResponse(BaseModel):
    message: str
    user_id: int

SECRET_KEY = "your-secret-key-change-in-production"
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 30

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="auth/login")

def verify_password(plain_password: str, hashed_password: str) -> bool:
    """验证密码，支持多种哈希格式"""
    try:
        print(f"🔐 验证密码，哈希前缀: {hashed_password[:10]}")
        
        if hashed_password.startswith('$2b$'):
            try:
                return pwd_context.verify(plain_password, hashed_password)
            except Exception as e:
                print(f"❌ bcrypt验证失败: {e}")
                return False
        
        elif hashed_password.startswith('sha256:'):
            import hashlib
            test_hash = "sha256:" + hashlib.sha256(plain_password.encode()).hexdigest()
            return test_hash == hashed_password
        
        elif len(hashed_password) == 64: 
            import hashlib
            test_hash = hashlib.sha256(plain_password.encode()).hexdigest()
            return test_hash == hashed_password
            
        else:
            print(f"❌ 未知哈希格式: {hashed_password[:20]}...")
            return False
            
    except Exception as e:
        print(f"❌ 密码验证异常: {e}")
        return False

def get_password_hash(password: str) -> str:
    """生成密码哈希，强制使用bcrypt"""
    try:
        if len(password) > 50:
            password = password[:50]
        
        return pwd_context.hash(password)
        
    except Exception as e:
        print(f"❌ bcrypt哈希失败: {e}")

        try:
            if len(password) > 30:
                truncated = password[:30]
                return pwd_context.hash(truncated)
        except Exception as e2:
            print(f"❌ 截断密码bcrypt也失败: {e2}")
        
        print("⚠️ 使用最终备用方案")
        import hashlib
        return "sha256:" + hashlib.sha256(password.encode()).hexdigest()

def create_access_token(data: dict):
    to_encode = data.copy()
    expire = datetime.utcnow() + timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    to_encode.update({"exp": expire})
    
    if "sub" in to_encode and isinstance(to_encode["sub"], (int, float)):
        to_encode["sub"] = str(to_encode["sub"])
    
    encoded_jwt = jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)
    print(f"生成Token: sub={to_encode['sub']}, exp={to_encode['exp']}")
    return encoded_jwt

async def get_current_user(token: str = Depends(oauth2_scheme), db: Session = Depends(get_db)):
    credentials_exception = HTTPException(
        status_code=401,
        detail="Not authenticated",
        headers={"WWW-Authenticate": "Bearer"},
    )
    try:
        print(f"验证Token: {token}")
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        username = payload.get("sub")
        print(f"从Token解析的用户名: {username}, 类型: {type(username)}")
        
        if username is None:
            raise credentials_exception
            
        username = str(username)
        print(f"转换后的用户名: {username}")
        
    except JWTError as e:
        print(f"Token验证失败: {e}")
        raise credentials_exception
        
    user = db.query(User).filter(User.username == username).first()
    if user is None:
        print(f"用户不存在: {username}")
        raise credentials_exception
    
    print(f"用户验证成功: {user.username}, 角色: {user.role}, ID: {user.id}")
    return user

def require_role(required_role: UserRole):
    def decorator(func):
        async def wrapper(current_user: User = Depends(get_current_user), *args, **kwargs):
            if current_user.role != required_role:
                raise HTTPException(
                    status_code=403,
                    detail=f"需要{required_role.value}权限"
                )
            return await func(current_user=current_user, *args, **kwargs)
        return wrapper
    return decorator


import json

class RiskService:
    @staticmethod
    def calculate_risk_level(probability: float) -> RiskLevel:
        if probability < 30:
            return RiskLevel.LOW
        elif probability < 60:
            return RiskLevel.MEDIUM
        else:
            return RiskLevel.HIGH
    
    @staticmethod
    def generate_auto_advice(risk_level: RiskLevel) -> str:
        advice_map = {
            RiskLevel.LOW: "风险较低，建议定期复查，保持健康生活方式。",
            RiskLevel.MEDIUM: "中等风险，建议密切观察，1个月内复查。",
            RiskLevel.HIGH: "高风险，建议尽快就医进行进一步检查。"
        }
        return advice_map[risk_level]

class RecordService:
    @staticmethod
    def create_record(db: Session, patient_id: int, table_data: dict, ecg_data: dict = None, prediction_result: dict = None):
        if prediction_result is None:
            probability = 45.0
            prediction = "positive" if probability > 50 else "negative"
        else:
            probability = prediction_result.get('positive_probability', 45.0)
            prediction = prediction_result.get('prediction', 'negative')
        
        risk_level = RiskService.calculate_risk_level(probability)
        auto_advice = RiskService.generate_auto_advice(risk_level)
        
        record = PatientRecord(
            patient_id=patient_id,
            table_data=json.dumps(table_data),
            ecg_data=json.dumps(ecg_data) if ecg_data else None,
            has_ecg=ecg_data is not None,
            prediction=prediction,
            positive_probability=probability,
            risk_level=risk_level,
            attention_weights=json.dumps(prediction_result.get('attention_weights', []) if prediction_result else []),
            auto_advice=auto_advice
        )
        
        db.add(record)
        db.commit()
        db.refresh(record)
        return record

class DoctorPatientService:
    @staticmethod
    def add_patient_to_doctor(db: Session, doctor_id: int, patient_id: int):
        relationship = DoctorPatient(
            doctor_id=doctor_id,
            patient_id=patient_id
        )
        db.add(relationship)
        db.commit()
        return relationship
    
    @staticmethod
    def get_doctor_patients(db: Session, doctor_id: int):
        return db.query(User).join(
            DoctorPatient,
            DoctorPatient.patient_id == User.id
        ).filter(DoctorPatient.doctor_id == doctor_id).all()


class Config:
    table_dim = 51
    num_classes = 2
    target_height = 224
    target_width = 224
    swin_embed_dim = 128
    swin_depths = [2, 2, 6, 2]
    swin_num_heads = [4, 8, 16, 32]
    swin_window_size = 7
    swin_drop_rate = 0.1
    dim = 256
    table_depth = 4
    fusion_depth = 2
    heads = 8
    dropout = 0.1
    ecg_num_heads = 8
    ecg_hidden_dim = 512
    ecg_transformer_layers = 4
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


class GatedLinearUnit(nn.Module):
    def __init__(self, units):
        super().__init__()
        self.linear = nn.Linear(units, units)
        self.sigmoid = nn.Linear(units, units)
        self.sigmoid_act = nn.Sigmoid()

    def forward(self, x):
        return self.linear(x) * self.sigmoid_act(self.sigmoid(x))

class GatedResidualNetwork(nn.Module):
    def __init__(self, units, dropout_rate):
        super().__init__()
        self.units = units
        self.elu_dense = nn.Linear(units, units)
        self.elu_act = nn.ELU()
        self.linear_dense = nn.Linear(units, units)
        self.dropout = nn.Dropout(dropout_rate)
        self.gated_linear_unit = GatedLinearUnit(units)
        self.layer_norm = nn.LayerNorm(units)
        self.project = nn.Linear(units, units) if units != units else nn.Identity()

    def forward(self, x):
        residual = x
        x = self.elu_act(self.elu_dense(x))
        x = self.linear_dense(x)
        x = self.dropout(x)
        if residual.shape[-1] != self.units:
            residual = self.project(residual)
        x = residual + self.gated_linear_unit(x)
        return self.layer_norm(x)

class VariableSelection(nn.Module):
    def __init__(self, num_features, units, dropout_rate):
        super().__init__()
        self.units = units
        self.num_features = num_features
        
        self.grns = nn.ModuleList([
            GatedResidualNetwork(units, dropout_rate) 
            for _ in range(num_features)
        ])
        
        self.grn_concat = GatedResidualNetwork(units, dropout_rate)
        self.softmax = nn.Sequential(
            nn.Linear(units, num_features),
            nn.Softmax(dim=1))
        
        self.numeric_projections = nn.ModuleDict()
        self.embedding_layers = nn.ModuleDict()
        self.attention_weights = None
        
        self._build_projections()

    def _build_projections(self):
        for name in Config.FEATURE_NAMES:
            if name in Config.NUMERIC_FEATURES:
                self.numeric_projections[name] = nn.Linear(1, self.units)
            else:
                vocab_size = len(Config.CATEGORICAL_FEATURES_WITH_VOCABULARY[name])
                self.embedding_layers[name] = nn.Embedding(vocab_size, self.units)

    def forward(self, features):
        projected = []
        feature_names = list(features.keys())
        
        for name in feature_names:
            x = features[name].to(next(self.parameters()).device)
            
            if name in self.numeric_projections:
                if x.dim() == 1:
                    x = x.unsqueeze(-1)
                elif x.dim() == 2 and x.shape[1] == 1:
                    pass  
                else:
                    x = x.unsqueeze(-1)
                
                proj = self.numeric_projections[name](x)
            else:
                vocab_size = len(Config.CATEGORICAL_FEATURES_WITH_VOCABULARY[name])
                x = x.long().clamp(0, vocab_size-1)
                if x.dim() > 1:
                    x = x.squeeze(-1)
                proj = self.embedding_layers[name](x)
            
            projected.append(proj)
        
        concat = torch.stack(projected, dim=1) 
        
        v = self.grn_concat(concat.mean(dim=1))  
        self.attention_weights = self.softmax(v)  
        
        processed_features = []
        for i in range(self.num_features):
            processed = self.grns[i](concat[:, i, :])  
            processed_features.append(processed.unsqueeze(1))  
        
        processed = torch.cat(processed_features, dim=1)  
        
        # 应用注意力权重
        weighted_sum = torch.sum(self.attention_weights.unsqueeze(-1) * processed, dim=1)  
        
        return weighted_sum

class LeadSwinEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        from timm.models.swin_transformer import SwinTransformer
        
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
        
        self.output_dim = self._get_swin_output_dim()
        
        if self.output_dim != Config.dim:
            self.proj = nn.Sequential(
                nn.Linear(self.output_dim, Config.dim),
                nn.GELU(),
                nn.Dropout(Config.dropout),
                nn.LayerNorm(Config.dim)
            )
        else:
            self.proj = nn.Identity()
    
    def _get_swin_output_dim(self):
        with torch.no_grad():
            test_input = torch.randn(1, 3, Config.target_height, Config.target_height)
            features = self.swin.forward_features(test_input)
            if features.dim() == 4:
                return features.shape[1]
            elif features.dim() == 3:
                return features.shape[-1]
            else:
                return Config.swin_embed_dim * 8
    
    def forward(self, x):
        batch_size, num_leads = x.shape[0], x.shape[1]
        x = x.view(-1, 3, Config.target_height, Config.target_height)
        features = self.swin.forward_features(x)
        
        if features.dim() == 4:
            features = features.mean(dim=[2, 3])
        elif features.dim() == 3:
            if features.shape[1] > 1:
                features = features.mean(dim=1)
            else:
                features = features.squeeze(1)
        
        features = self.proj(features)
        features = features.view(batch_size, num_leads, -1)
        
        return features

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
            batch_first=True
        )
        
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=Config.ecg_transformer_layers
        )
        
        self.cls_token = nn.Parameter(torch.randn(1, 1, Config.dim) * 0.02)
        self.norm = nn.LayerNorm(Config.dim)
        
    def forward(self, x):
        batch_size = x.shape[0]
        x = x + self.pos_embed
        
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        
        x = self.transformer(x)
        
        cls_feature = x[:, 0]
        cls_feature = self.norm(cls_feature)
        
        return cls_feature

class CrossAttention(nn.Module):
    def __init__(self, dim, heads, dropout):
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.dropout = dropout
        
        self.query = nn.Linear(dim, dim)
        self.key = nn.Linear(dim, dim)
        self.value = nn.Linear(dim, dim)
        
        self.proj = nn.Linear(dim, dim)
        self.dropout_layer = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(dim)
        
    def forward(self, x, context):
        batch_size = x.size(0)
        
        if x.dim() == 2:
            x = x.unsqueeze(1) 
        if context.dim() == 2:
            context = context.unsqueeze(1)  
        
        q = self.query(x)  
        k = self.key(context)  
        v = self.value(context)  
        
        scores = torch.matmul(q, k.transpose(-2, -1)) / (self.dim ** 0.5)
        attn_weights = torch.softmax(scores, dim=-1)
        attn_weights = self.dropout_layer(attn_weights)
        
        output = torch.matmul(attn_weights, v)  
        output = self.proj(output)
        output = self.dropout_layer(output)
        
        output = self.layer_norm(x + output)
        
        return output.squeeze(1)

class MultimodalModel(nn.Module):
    def __init__(self):
        super().__init__()
        
        self.numeric_features = Config.NUMERIC_FEATURES
        self.categorical_features = Config.CATEGORICAL_FEATURES_WITH_VOCABULARY
        self.feature_names = Config.FEATURE_NAMES

        self.table_processor = VariableSelection(
            num_features=Config.table_dim,
            units=Config.dim,
            dropout_rate=Config.dropout
        )
        
        self.lead_encoder = LeadSwinEncoder()
        self.lead_transformer = LeadTransformer()
        
        self.table_to_img_attn = CrossAttention(
            dim=Config.dim,
            heads=Config.heads,
            dropout=Config.dropout
        )
        
        self.img_to_table_attn = CrossAttention(
            dim=Config.dim,
            heads=Config.heads,
            dropout=Config.dropout
        )
        
        self.fusion_proj = nn.Sequential(
            nn.Linear(Config.dim * 2, Config.dim),
            nn.GELU(),
            nn.Dropout(Config.dropout),
            nn.LayerNorm(Config.dim))
        
        self.classifier = nn.Sequential(
            nn.LayerNorm(Config.dim),
            nn.Linear(Config.dim, Config.dim),
            nn.GELU(),
            nn.Dropout(Config.dropout),
            nn.Linear(Config.dim, Config.num_classes)
        )

    def forward(self, table_data, ecg_leads, has_image=None):
        ordered_table_data = {}
        for feat_name in self.feature_names:
            if feat_name in table_data:
                ordered_table_data[feat_name] = table_data[feat_name]
            else:
                device = next(self.parameters()).device
                if feat_name in self.numeric_features:
                    ordered_table_data[feat_name] = torch.tensor([0.0], device=device)
                else:
                    ordered_table_data[feat_name] = torch.tensor([0.0], device=device)
        
        table_feat = self.table_processor(ordered_table_data)
        
        batch_size = ecg_leads.size(0)
        
        if has_image is None or has_image.all():
            lead_features = self.lead_encoder(ecg_leads)
            ecg_feat = self.lead_transformer(lead_features)
        elif has_image is not None and not has_image.any():
            ecg_feat = torch.zeros(batch_size, Config.dim, device=table_feat.device)
        else:
            ecg_feat = torch.zeros(batch_size, Config.dim, device=table_feat.device)
            if has_image.sum() > 0:
                valid_indices = has_image.squeeze().bool()
                lead_features = self.lead_encoder(ecg_leads[valid_indices])
                ecg_feat[valid_indices] = self.lead_transformer(lead_features)
        
        table_attended = self.table_to_img_attn(table_feat, ecg_feat)
        img_attended = self.img_to_table_attn(ecg_feat, table_feat)
        
        print(f"table_attended shape: {table_attended.shape}")
        print(f"img_attended shape: {img_attended.shape}")
        
        if table_attended.shape != img_attended.shape:
            print(f"Warning: Shape mismatch - table_attended: {table_attended.shape}, img_attended: {img_attended.shape}")
            if table_attended.shape[0] != img_attended.shape[0]:
                min_batch = min(table_attended.shape[0], img_attended.shape[0])
                table_attended = table_attended[:min_batch]
                img_attended = img_attended[:min_batch]
        
        fused = torch.cat([table_attended, img_attended], dim=-1)
        fused = self.fusion_proj(fused)
        
        return self.classifier(fused)

def segment_ecg_image(image: Image.Image) -> Dict[str, str]:
 
    from skimage import exposure
    
    img_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    height, width = img_cv.shape[:2]
    print(f"图像尺寸：{width}x{height}")
    
    lead_rois = {
        'I': [46, 260, 116, 1626],
        'II': [254, 486, 140, 1626],
        'III': [488, 724, 142, 1624],
        'aVR': [736, 970, 142, 1624],
        'aVL': [948, 1198, 136, 1626],
        'aVF': [1202, 1432, 136, 1624],
        'V1': [54, 256, 1634, 3152],
        'V2': [258, 490, 1628, 3150],
        'V3': [490, 704, 1632, 3148],
        'V4': [700, 970, 1630, 3150],
        'V5': [958, 1192, 1634, 3154],
        'V6': [1216, 1448, 1630, 3152],
    }
    
    segmented_leads = {}
    
    for lead_name, (top, bottom, left, right) in lead_rois.items():
        top = max(0, top)
        bottom = min(height, bottom)
        left = max(0, left)
        right = min(width, right)
        
        roi = img_cv[top:bottom, left:right]
        
        roi_no_grid = roi.copy()
        mask_red = (roi_no_grid[:, :, 2] > 180) & (roi_no_grid[:, :, 1] < 100) & (roi_no_grid[:, :, 0] < 100)
        roi_no_grid[mask_red] = [255, 255, 255]  
        
        gray = cv2.cvtColor(roi_no_grid, cv2.COLOR_BGR2GRAY)
        
        gray_eq = exposure.equalize_adapthist(gray, clip_limit=0.03)
        gray_eq = (gray_eq * 255).astype(np.uint8)
        
        _, binary = cv2.threshold(gray_eq, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        segmented_leads[lead_name] = img_to_base64(binary)
    
    return segmented_leads

def img_to_base64(img_cv: np.ndarray) -> str:
    _, img_encoded = cv2.imencode('.png', img_cv)
    img_base64 = base64.b64encode(img_encoded).decode('utf-8')
    return f"data:image/png;base64,{img_base64}"

def base64_to_img(base64_str: str) -> Image.Image:
    base64_data = base64_str.split(',')[-1]
    img_bytes = base64.b64decode(base64_data)
    img = Image.open(io.BytesIO(img_bytes)).convert('RGB')
    return img

def preprocess_lead_image(img: Image.Image, lead_name: str) -> torch.Tensor:
    orig_w, orig_h = img.size
    target_h, target_w = Config.target_height, Config.target_width
    ratio = min(target_w/orig_w, target_h/orig_h)
    new_w, new_h = int(orig_w * ratio), int(orig_h * ratio)
    
    transform = transforms.Compose([
        transforms.Resize((new_h, new_w), transforms.InterpolationMode.BILINEAR),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    img_tensor = transform(img)
    
    pad_w = target_w - new_w
    pad_h = target_h - new_h
    img_tensor = torch.nn.functional.pad(img_tensor, (0, pad_w, 0, pad_h), mode='constant', value=0)
    
    return img_tensor

def normalize_table_data(raw_data: Dict[str, float], means: pd.Series, stds: pd.Series) -> Dict[str, torch.Tensor]:
    normalized_data = {}
    
    for feat_name in Config.FEATURE_NAMES:
        if feat_name not in raw_data:
            if feat_name in Config.NUMERIC_FEATURES:
                default_value = means.get(feat_name, 0.0)
                print(f"使用默认值 for {feat_name}: {default_value}")
            else:
                default_value = 0.0
                print(f"使用默认值 for {feat_name}: {default_value}")
        else:
            default_value = raw_data[feat_name]
        
        value = default_value
        
        if feat_name in Config.NUMERIC_FEATURES:
            mean_val = means.get(feat_name, 0.0)
            std_val = stds.get(feat_name, 1.0)
            normalized = (value - mean_val) / (std_val + 1e-6)
            normalized_data[feat_name] = torch.FloatTensor([normalized])
        else:
            normalized_data[feat_name] = torch.FloatTensor([value])
    
    print(f"表格数据预处理完成，共处理{len(normalized_data)}个特征")
    return normalized_data

def convert_to_serializable(obj):
    if isinstance(obj, (np.integer, np.int32, np.int64)):
        return int(obj)
    elif isinstance(obj, (np.floating, np.float32, np.float64)):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, (list, tuple)):
        return [convert_to_serializable(item) for item in obj]
    elif isinstance(obj, dict):
        return {key: convert_to_serializable(value) for key, value in obj.items()}
    elif isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    else:
        return str(obj)

def generate_blank_ecg_leads() -> Dict[str, str]:
    blank_leads = {}
    lead_names = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']
    
    for lead_name in lead_names:
        blank_img = np.ones((224, 224, 3), dtype=np.uint8) * 255  
        
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(blank_img, lead_name, (80, 120), font, 1, (0, 0, 0), 2)
        cv2.putText(blank_img, "No ECG", (60, 160), font, 0.7, (128, 128, 128), 1)
        
        blank_leads[lead_name] = img_to_base64(blank_img)
    
    return blank_leads

app = FastAPI(title="ECG多模态预测平台", version="2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model: Optional[MultimodalModel] = None
feature_means: Optional[pd.Series] = None
feature_stds: Optional[pd.Series] = None

@app.on_event("startup")
async def load_model_and_stats():
    global model, feature_means, feature_stds
    
    try:
        model_path = "best_swin_model.pth"
        if not os.path.exists(model_path):
            possible_paths = [
                "./best_swin_model.pth",
                "../best_swin_model.pth", 
                "model_weights/best_swin_model.pth"
            ]
            for path in possible_paths:
                if os.path.exists(path):
                    model_path = path
                    break
            else:
                raise Exception(f"模型文件未找到，请确保best_swin_model.pth在可访问路径")
        
        print(f"加载模型权重: {model_path}")
        
        model = MultimodalModel().to(Config.device)
        print("模型结构初始化完成")
        
        state_dict = torch.load(model_path, map_location=Config.device)
        
        model_state_dict = model.state_dict()
        
        new_state_dict = OrderedDict()
        for k, v in state_dict.items():
            name = k.replace("module.", "") if k.startswith("module.") else k
            if name in model_state_dict:
                if v.shape == model_state_dict[name].shape:
                    new_state_dict[name] = v
                else:
                    print(f"跳过形状不匹配的参数: {name} ({v.shape} != {model_state_dict[name].shape})")
            else:
                print(f"跳过未知参数: {name}")
        
        model.load_state_dict(new_state_dict, strict=False)
        model.eval()
        print(f"模型权重加载成功，运行设备：{Config.device}")
        
        train_df_paths = [
            "G:/projects/muti-model/output_csv/muti_train_img.csv",
            "./muti_train_img.csv",
            "../output_csv/muti_train_img.csv"
        ]
        
        train_df = None
        for path in train_df_paths:
            if os.path.exists(path):
                train_df = pd.read_csv(path)
                print(f"加载训练数据: {path}")
                break
        
        if train_df is not None:
            missing_features = set(Config.NUMERIC_FEATURES) - set(train_df.columns)
            if missing_features:
                print(f"训练数据缺少特征: {missing_features}")
            
            available_features = set(Config.NUMERIC_FEATURES) & set(train_df.columns)
            feature_means = train_df[list(available_features)].mean()
            feature_stds = train_df[list(available_features)].std()
            
            feature_means = {k: float(v) for k, v in feature_means.items()}
            feature_stds = {k: float(v) for k, v in feature_stds.items()}
            
            print(f"训练数据统计信息加载成功，覆盖{len(available_features)}个特征")
        else:
            feature_means = {feat: 0.0 for feat in Config.NUMERIC_FEATURES}
            feature_stds = {feat: 1.0 for feat in Config.NUMERIC_FEATURES}
            print("使用默认标准化参数（建议提供训练集CSV以获得最佳效果）")
            
    except Exception as e:
        print(f"模型加载失败: {str(e)}")
        import traceback
        traceback.print_exc()

class PredictionRequest(BaseModel):
    table_data: Dict[str, float]  
    ecg_leads: Optional[Dict[str, str]] = None 
    has_ecg: bool = True  

@app.post("/auth/register", response_model=RegisterResponse)
def register(user_data: dict, db: Session = Depends(get_db)):
    try:
        print(f"注册请求数据: {user_data}")
        
        existing = db.query(User).filter(
            (User.username == user_data["username"]) | 
            (User.email == user_data["email"])
        ).first()
        
        if existing:
            print(f"用户已存在: {user_data['username']}")
            raise HTTPException(status_code=400, detail="用户已存在")
        
        hashed_password = get_password_hash(user_data["password"])
        user = User(
            username=user_data["username"],
            email=user_data["email"],
            hashed_password=hashed_password,
            full_name=user_data["full_name"],
            role=UserRole(user_data["role"])
        )
        
        db.add(user)
        db.commit()
        db.refresh(user)
        
        print(f"注册成功: {user.username} (ID: {user.id})")
        
        return RegisterResponse(message="注册成功", user_id=user.id)
        
    except HTTPException:
        raise
    except Exception as e:
        print(f"注册失败: {str(e)}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"注册失败: {str(e)}")
    


@app.post("/auth/login", response_model=LoginResponse)
def login(form_data: OAuth2PasswordRequestForm = Depends(), db: Session = Depends(get_db)):
    print(f"登录请求: username={form_data.username}")
    
    try:
        user = db.query(User).filter(User.username == form_data.username).first()
        
        if not user:
            print(f"用户不存在: {form_data.username}")
            raise HTTPException(status_code=401, detail="用户名或密码错误")
        
        print(f"验证密码，用户ID: {user.id}, 用户名: {user.username}")
        if not verify_password(form_data.password, user.hashed_password):
            print(f"密码错误: {form_data.username}")
            raise HTTPException(status_code=401, detail="用户名或密码错误")
        
        print(f"登录成功: {user.username}, 角色: {user.role.value}")
        
        token = create_access_token(data={"sub": str(user.username)})  
        
        return LoginResponse(
            access_token=token,
            token_type="bearer",
            user=UserResponse(
                id=user.id,
                username=user.username,
                role=user.role.value,
                email=user.email,
                full_name=user.full_name
            )
        )
        
    except HTTPException:
        raise
    except Exception as e:
        print(f"登录过程错误: {str(e)}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"登录失败: {str(e)}")

@app.get("/auth/me", response_model=UserResponse)
async def get_current_user_info(current_user: User = Depends(get_current_user)):
    """获取当前登录用户信息"""
    return UserResponse(
        id=current_user.id,
        username=current_user.username,
        role=current_user.role.value,
        full_name=current_user.full_name,
        email=current_user.email
    )

from pydantic import BaseModel

class DoctorItem(BaseModel):
    id: int
    username: str
    full_name: str

@app.get("/doctors", response_model=List[DoctorItem])
async def list_doctors(db: Session = Depends(get_db), current_user: User = Depends(get_current_user)):
    doctors = db.query(User).filter(User.role == UserRole.DOCTOR).all()
    return [DoctorItem(id=u.id, username=u.username, full_name=u.full_name or u.username) for u in doctors]




from fastapi import Depends, HTTPException

def require_patient(current_user: User = Depends(get_current_user)) -> User:
    if current_user.role != UserRole.PATIENT:
        raise HTTPException(status_code=403, detail="需要patient权限")
    return current_user

def require_doctor(current_user: User = Depends(get_current_user)) -> User:
    if current_user.role != UserRole.DOCTOR:
        raise HTTPException(status_code=403, detail="需要doctor权限")
    return current_user


@app.post("/patient/upload")
def upload_record(
    table_data: str = Form(...),
    ecg_image: Optional[UploadFile] = None,
    current_user: User = Depends(get_current_user),
    doctor_id: Optional[int] = Form(None),
    db: Session = Depends(get_db)
):
    if current_user.role != UserRole.PATIENT:
        raise HTTPException(status_code=403, detail="需要患者权限")
    

    if doctor_id:
        doctor = db.query(User).filter(User.id == doctor_id, User.role == UserRole.DOCTOR).first()
        if not doctor:
            raise HTTPException(status_code=400, detail="无效的医生ID")
        exists = db.query(DoctorPatient).filter(
            DoctorPatient.doctor_id == doctor.id,
            DoctorPatient.patient_id == current_user.id
        ).first()
        if not exists:
            db.add(DoctorPatient(doctor_id=doctor.id, patient_id=current_user.id))
            db.commit()
    
    try:
        print(f"开始处理上传记录，用户ID: {current_user.id}, 用户名: {current_user.username}")
        

        try:
            table_data_dict = json.loads(table_data)
            print(f"表格数据解析成功，特征数: {len(table_data_dict)}")
        except json.JSONDecodeError as e:
            print(f"表格数据JSON解析失败: {e}")
            raise HTTPException(status_code=400, detail=f"表格数据格式错误: {str(e)}")
        
        ecg_data = None
        has_ecg = False
        
        if ecg_image and ecg_image.filename:
            try:
                print(f"处理ECG图像: {ecg_image.filename}")
                contents = ecg_image.file.read()
                if len(contents) == 0:
                    print(" ECG图像文件为空")
                else:
                    img = Image.open(io.BytesIO(contents)).convert('RGB')
                    print(f"ECG图像加载成功，尺寸: {img.size}")
                    
                    segmented_leads = segment_ecg_image(img)
                    ecg_data = segmented_leads
                    has_ecg = True
                    print(f"ECG图像分割成功，导联数: {len(segmented_leads)}")
                
            except Exception as e:
                print(f" ECG图像处理失败: {str(e)}")
                import traceback
                traceback.print_exc()
                ecg_data = None
                has_ecg = False
        
        
        prediction_result = None
        try:
            
            probability = 25.0 
            
            
            if table_data_dict.get('CRP1', 0) > 50:
                probability += 30
            if table_data_dict.get('FeverDay', 0) > 7:
                probability += 25
            if table_data_dict.get('Age', 0) > 60:
                probability += 15
            if table_data_dict.get('ecg_is_abnormal', 0) == 1:
                probability += 20
            
          
            probability = min(max(probability, 5.0), 95.0)
            prediction = "positive" if probability > 50 else "negative"
            
            prediction_result = {
                "prediction": prediction,
                "positive_probability": probability,
                "attention_weights": [
                    {"feature_name": "CRP1", "weight": 0.3},
                    {"feature_name": "FeverDay", "weight": 0.25},
                    {"feature_name": "Age", "weight": 0.15},
                    {"feature_name": "WBC1", "weight": 0.1},
                    {"feature_name": "PLT1", "weight": 0.08}
                ]
            }
            print(f"预测完成: {prediction}, 概率: {probability}%")
                
        except Exception as e:
            print(f"预测过程失败: {str(e)}")
            prediction_result = {
                "prediction": "negative", 
                "positive_probability": 45.0,
                "attention_weights": []
            }
        

        try:
            print("开始创建数据库记录...")
            
          
            risk_level = RiskService.calculate_risk_level(prediction_result['positive_probability'])
            auto_advice = RiskService.generate_auto_advice(risk_level)
            
            
            record = PatientRecord(
                patient_id=current_user.id,
                table_data=json.dumps(table_data_dict, ensure_ascii=False),
                ecg_data=json.dumps(ecg_data, ensure_ascii=False) if ecg_data else None,
                has_ecg=has_ecg,
                prediction=prediction_result['prediction'],
                positive_probability=prediction_result['positive_probability'],
                risk_level=risk_level,
                attention_weights=json.dumps(prediction_result.get('attention_weights', []), ensure_ascii=False),
                auto_advice=auto_advice,
                reviewed=False
            )
            
            print(f"记录对象创建: patient_id={record.patient_id}, risk_level={risk_level.value}")
            
           
            db.add(record)
            db.commit()
            db.refresh(record)
            
            print(f"记录创建成功，记录ID: {record.id}")
            
            return {
                "message": "上传成功",
                "record_id": record.id,
                "risk_level": record.risk_level.value,
                "auto_advice": record.auto_advice,
                "prediction_result": prediction_result
            }
            
        except Exception as e:
            print(f"记录创建失败: {str(e)}")
            db.rollback()
            import traceback
            traceback.print_exc()
            raise HTTPException(status_code=500, detail=f"记录保存失败: {str(e)}")
        
    except HTTPException:
        raise
    except Exception as e:
        print(f"上传处理总体失败: {str(e)}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"上传失败: {str(e)}")

@app.get("/patient/dashboard", response_model=PatientDashboardResponse)
def get_patient_dashboard(
    current_user: User = Depends(require_patient),
    db: Session = Depends(get_db)
):
    try:
        print(f"获取患者仪表盘数据，患者ID: {current_user.id}")
        
        # 获取记录统计
        total_records = db.query(PatientRecord).filter(
            PatientRecord.patient_id == current_user.id
        ).count()
        
        pending_reviews = db.query(PatientRecord).filter(
            PatientRecord.patient_id == current_user.id,
            PatientRecord.reviewed == False
        ).count()
        
        
        doctors_count = db.query(DoctorPatient).filter(
            DoctorPatient.patient_id == current_user.id
        ).count()
        
        
        latest_record = None
        db_latest_record = db.query(PatientRecord).filter(
            PatientRecord.patient_id == current_user.id
        ).order_by(PatientRecord.created_at.desc()).first()
        
        if db_latest_record:
            
            risk_level = db_latest_record.risk_level.value if db_latest_record.risk_level else "unknown"
            probability = float(db_latest_record.positive_probability) if db_latest_record.positive_probability else 0.0
            auto_advice = db_latest_record.auto_advice or "暂无建议"
            record_date = db_latest_record.created_at.strftime("%Y-%m-%d") if db_latest_record.created_at else "未知日期"
            
            latest_record = PatientRecordResponse(
                risk_level=risk_level,
                probability=probability,
                auto_advice=auto_advice,
                date=record_date
            )
        
       
        stats = DashboardStats(
            total_patients=doctors_count or 0,
            total_records=total_records or 0,
            pending_reviews=pending_reviews or 0
        )
        
        
        response_data = PatientDashboardResponse(
            latest_record=latest_record,
            stats=stats
        )
        
        print(f"患者仪表盘数据: {response_data.dict()}")
        return response_data
        
    except Exception as e:
        print(f"获取患者仪表盘失败: {str(e)}")
        import traceback
        traceback.print_exc()
        
        
        return PatientDashboardResponse(
            latest_record=None,
            stats=DashboardStats()
        )
    
class BindDoctorRequest(BaseModel):
    doctor_id: int

@app.post("/patient/select-doctor")
def select_doctor(
    req: BindDoctorRequest,
    current_user: User = Depends(require_patient),
    db: Session = Depends(get_db)
):
    
    doctor = db.query(User).filter(User.id == req.doctor_id, User.role == UserRole.DOCTOR).first()
    if not doctor:
        raise HTTPException(status_code=404, detail="医生不存在")

   
    exists = db.query(DoctorPatient).filter(
        DoctorPatient.doctor_id == doctor.id,
        DoctorPatient.patient_id == current_user.id
    ).first()
    if exists:
        return {"message": "已经绑定该医生"}

   
    rel = DoctorPatient(doctor_id=doctor.id, patient_id=current_user.id)
    db.add(rel)
    db.commit()
    return {"message": "绑定成功"}


@app.get("/doctor/patients", response_model=List[PatientListItem])
def get_my_patients(
    current_user: User = Depends(require_doctor),
    db: Session = Depends(get_db)
):
    try:
        patients = DoctorPatientService.get_doctor_patients(db, current_user.id)
        
        result = []
        for patient in patients:
            
            latest_record = db.query(PatientRecord).filter(
                PatientRecord.patient_id == patient.id
            ).order_by(PatientRecord.created_at.desc()).first()
            
            
            pending_count = db.query(PatientRecord).filter(
                PatientRecord.patient_id == patient.id,
                PatientRecord.reviewed == False
            ).count()
            
            result.append(PatientListItem(
                id=patient.id,
                name=patient.full_name,
                latest_risk=latest_record.risk_level.value if latest_record else "unknown",
                last_update=latest_record.created_at.strftime("%Y-%m-%d") if latest_record else "无记录",
                pending_reviews=pending_count
            ))
        
        return result
        
    except Exception as e:
        print(f"获取医生患者列表失败: {str(e)}")
        return []


@app.get("/patient/records", response_model=List[PatientRecordItem])
def get_patient_records(
    current_user: User = Depends(require_patient),
    db: Session = Depends(get_db),
):
    records = (db.query(PatientRecord)
                 .filter(PatientRecord.patient_id == current_user.id)
                 .order_by(PatientRecord.created_at.desc())
                 .all())

    return [
        PatientRecordItem(
            id=r.id,
            date=r.created_at.strftime("%Y-%m-%d %H:%M"),
            risk_level=r.risk_level.value,
            probability=round(r.positive_probability, 2),
            auto_advice=r.auto_advice,
            doctor_advice=r.doctor_advice,
            reviewed=r.reviewed,
            has_ecg=r.has_ecg,
        )
        for r in records
    ]

@app.post("/doctor/record/{record_id}/review")
def review_record(
    record_id: int,
    advice_data: dict,
    current_user: User = Depends(require_doctor),
    db: Session = Depends(get_db)
):
    record = db.query(PatientRecord).filter(
        PatientRecord.id == record_id
    ).first()
    
    if not record:
        raise HTTPException(status_code=404, detail="记录未找到")
    
   
    relationship = db.query(DoctorPatient).filter(
        DoctorPatient.doctor_id == current_user.id,
        DoctorPatient.patient_id == record.patient_id
    ).first()
    
    if not relationship:
        raise HTTPException(status_code=403, detail="无权审核此记录")
    
   
    record.doctor_advice = advice_data["advice"]
    record.reviewed = True
    record.reviewed_by = current_user.id
    record.reviewed_at = datetime.utcnow()
    
    db.commit()
    
    return {"message": "审核完成"}

@app.get("/doctor/dashboard", response_model=DoctorDashboardResponse)
def get_doctor_dashboard(
    current_user: User = Depends(require_doctor),
    db: Session = Depends(get_db)
):
    try:
        print(f"获取医生仪表盘数据，医生ID: {current_user.id}")
        
      
        patients = DoctorPatientService.get_doctor_patients(db, current_user.id)
        total_patients = len(patients)
        
      
        patient_ids = [patient.id for patient in patients]
        
        total_records = 0
        pending_reviews = 0
        risk_distribution = {"low": 0, "medium": 0, "high": 0}
        
        if patient_ids:
            total_records = db.query(PatientRecord).filter(
                PatientRecord.patient_id.in_(patient_ids)
            ).count()
            
            
            pending_reviews = db.query(PatientRecord).filter(
                PatientRecord.patient_id.in_(patient_ids),
                PatientRecord.reviewed == False
            ).count()
            
            
            records = db.query(PatientRecord).filter(
                PatientRecord.patient_id.in_(patient_ids)
            ).all()
            
            for record in records:
                if record.risk_level:
                    risk_level_str = record.risk_level.value 
                    risk_distribution[risk_level_str] = risk_distribution.get(risk_level_str, 0) + 1
        
        print(f"医生仪表盘统计 - 患者数: {total_patients}, 记录数: {total_records}, 待审核: {pending_reviews}")
        print(f"风险分布: {risk_distribution}")
        
        
        dashboard_data = DoctorDashboardResponse(
            stats=DashboardStats(
                total_patients=total_patients,
                total_records=total_records,
                pending_reviews=pending_reviews
            ),
            risk_distribution=RiskDistribution(
                low=risk_distribution.get("low", 0),
                medium=risk_distribution.get("medium", 0),
                high=risk_distribution.get("high", 0)
            )
        )
        
        print(f"医生仪表盘数据: {dashboard_data.dict()}")
        return dashboard_data
        
    except Exception as e:
        print(f"获取医生仪表盘失败: {str(e)}")
        import traceback
        traceback.print_exc()
        
        
        return DoctorDashboardResponse(
            stats=DashboardStats(
                total_patients=0,
                total_records=0,
                pending_reviews=0
            ),
            risk_distribution=RiskDistribution(
                low=0,
                medium=0,
                high=0
            )
        )
    
from typing import Any, Dict, List, Optional

class DoctorRecordDetail(BaseModel):
    id: int
    patient_id: int
    date: str
    risk_level: str
    probability: float
    auto_advice: str
    doctor_advice: Optional[str] = None
    reviewed: bool
    has_ecg: bool
    prediction: str
    table_data: Dict[str, Any] = {}
    ecg_data: Optional[Dict[str, Any]] = None
    attention_weights: List[Any] = []

@app.get("/doctor/record/{record_id}", response_model=DoctorRecordDetail)
def get_record_detail(
    record_id: int,
    current_user: User = Depends(require_doctor),
    db: Session = Depends(get_db),
):
    
    rec = db.query(PatientRecord).filter(PatientRecord.id == record_id).first()
    if not rec:
        raise HTTPException(status_code=404, detail="记录未找到")

   
    rel = db.query(DoctorPatient).filter(
        DoctorPatient.doctor_id == current_user.id,
        DoctorPatient.patient_id == rec.patient_id
    ).first()
    if not rel:
        raise HTTPException(status_code=403, detail="无权查看该记录")

    
    try:
        table_obj = json.loads(rec.table_data) if rec.table_data else {}
    except Exception:
        table_obj = {}
    try:
        ecg_obj = json.loads(rec.ecg_data) if rec.ecg_data else None
    except Exception:
        ecg_obj = None
    try:
        attn = json.loads(rec.attention_weights) if rec.attention_weights else []
    except Exception:
        attn = []

    return DoctorRecordDetail(
        id=rec.id,
        patient_id=rec.patient_id,
        date=rec.created_at.strftime("%Y-%m-%d %H:%M"),
        risk_level=rec.risk_level.value if rec.risk_level else "unknown",
        probability=float(rec.positive_probability or 0.0),
        auto_advice=rec.auto_advice or "",
        doctor_advice=rec.doctor_advice,
        reviewed=bool(rec.reviewed),
        has_ecg=bool(rec.has_ecg),
        prediction=rec.prediction or "",
        table_data=table_obj,
        ecg_data=ecg_obj,
        attention_weights=attn,
    )

@app.get("/doctor/patient/{patient_id}/records", response_model=List[PatientRecordItem])
def list_patient_records_for_doctor(
    patient_id: int,
    current_user: User = Depends(require_doctor),
    db: Session = Depends(get_db),
):
   
    rel = db.query(DoctorPatient).filter(
        DoctorPatient.doctor_id == current_user.id,
        DoctorPatient.patient_id == patient_id
    ).first()
    if not rel:
        raise HTTPException(status_code=403, detail="无权查看该患者记录")

    recs = (db.query(PatientRecord)
              .filter(PatientRecord.patient_id == patient_id)
              .order_by(PatientRecord.created_at.desc())
              .all())

    return [
        PatientRecordItem(
            id=r.id,
            date=r.created_at.strftime("%Y-%m-%d %H:%M"),
            risk_level=r.risk_level.value if r.risk_level else "unknown",
            probability=round(float(r.positive_probability or 0.0), 2),
            auto_advice=r.auto_advice or "",
            doctor_advice=r.doctor_advice,
            reviewed=bool(r.reviewed),
            has_ecg=bool(r.has_ecg),
        )
        for r in recs
    ]



@app.post("/api/segment-ecg", summary="分割ECG图像为12导联")
async def segment_ecg(file: UploadFile = File(...)):
    """
    上传原始ECG图像，返回自动分割后的12导联图像（base64编码）
    """
    try:
        
        contents = await file.read()
        img = Image.open(io.BytesIO(contents)).convert('RGB')
        
        
        segmented_leads = segment_ecg_image(img)
        
        return {
            "status": "success",
            "data": {
                "leads": segmented_leads,
                "lead_names": list(segmented_leads.keys())
            }
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"图像分割失败：{str(e)}")

@app.post("/api/predict", summary="多模态预测（表格+ECG）")
async def predict(request: PredictionRequest):
    """
    输入表格数据和12导联图像，返回预测结果和注意力权重
    """
    global model, feature_means, feature_stds
    
    if model is None:
        raise HTTPException(status_code=503, detail="模型未加载完成")
    
    try:
       
        print("开始处理表格数据")
        normalized_table = normalize_table_data(request.table_data, feature_means, feature_stds)
        print(f"表格数据预处理完成，特征数：{len(normalized_table)}")
        
        
        if request.has_ecg and request.ecg_leads:
            print("使用上传的ECG图像进行预测")
            
            lead_tensors = []
            lead_names = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']
            print(f"开始处理{len(lead_names)}个导联图像")
            
            for i, lead_name in enumerate(lead_names):
                if lead_name not in request.ecg_leads:
                    raise ValueError(f"缺少导联：{lead_name}")
                
                
                print(f"处理导联：{lead_name}（{i+1}/{12}）")
                img = base64_to_img(request.ecg_leads[lead_name])
                img_tensor = preprocess_lead_image(img, lead_name)
                lead_tensors.append(img_tensor)
                print(f"导联{lead_name}预处理完成，维度：{img_tensor.shape}")
            
            
            ecg_tensor = torch.stack(lead_tensors).unsqueeze(0).to(Config.device)
            has_image = torch.tensor([1.0], device=Config.device).unsqueeze(0)
            print(f"ECG张量拼接完成，维度：{ecg_tensor.shape}")
        else:
            print("无ECG图像，使用空白图像进行预测")
            
            lead_tensors = []
            lead_names = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']
            
            for lead_name in lead_names:
                
                blank_tensor = torch.zeros(3, Config.target_height, Config.target_width)
                lead_tensors.append(blank_tensor)
                print(f"生成空白导联：{lead_name}")
            
            
            ecg_tensor = torch.stack(lead_tensors).unsqueeze(0).to(Config.device)
            has_image = torch.tensor([0.0], device=Config.device).unsqueeze(0)
            print(f"空白ECG张量拼接完成，维度：{ecg_tensor.shape}")
        
       
        print("开始模型预测")
        with torch.no_grad():
            
            table_input = {k: v.to(Config.device) for k, v in normalized_table.items()}
            
            
            print(f" 表格输入特征数：{len(table_input)}")
            print(f" ECG输入维度：{ecg_tensor.shape}")
            print(f" has_image维度：{has_image.shape}")
            print(f"是否有ECG图像：{request.has_ecg}")
            
            
            outputs = model(table_input, ecg_tensor, has_image)
            print("模型前向传播完成")
            
            probs = torch.softmax(outputs, dim=1).cpu().numpy()[0]
            positive_prob = probs[1] * 100  
            prediction = "阳性" if positive_prob > 50 else "阴性"
            print(f"预测完成：{prediction}，阳性概率：{positive_prob:.2f}%")
            
            
            if hasattr(model.table_processor, 'attention_weights') and model.table_processor.attention_weights is not None:
                attention_weights = model.table_processor.attention_weights.cpu().numpy()[0]
               
                feature_weights = [
                    {"feature_name": feat, "weight": float(attention_weights[i])}
                    for i, feat in enumerate(Config.FEATURE_NAMES)
                ]
                
                feature_weights.sort(key=lambda x: x["weight"], reverse=True)
            else:
                
                feature_weights = [
                    {"feature_name": feat, "weight": 1.0 / len(Config.FEATURE_NAMES)}
                    for feat in Config.FEATURE_NAMES
                ]
                print("使用默认注意力权重")
        
        print("所有预测步骤完成")
        
        
        result_data = {
            "prediction": prediction,
            "positive_probability": float(positive_prob),  
            "attention_weights": convert_to_serializable(feature_weights),
            "top_features": convert_to_serializable(feature_weights[:5]),  
            "has_ecg": request.has_ecg  
        }
        
        return {
            "status": "success",
            "data": result_data
        }
    
    except Exception as e:
        import traceback
        error_detail = traceback.format_exc()  # 获取完整堆栈
        print(f" 预测失败！详细错误：\n{error_detail}")
        raise HTTPException(
            status_code=500, 
            detail=f"预测失败：{str(e)}（查看后端控制台获取完整错误信息）"
        )

@app.get("/api/health", summary="服务健康检查")
async def health_check():
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "device": str(Config.device)
    }

@app.get("/")
async def root():
    return {"message": "ECG多模态预测平台", "version": "2.0"}

if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.DEBUG)
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True, log_level="debug")