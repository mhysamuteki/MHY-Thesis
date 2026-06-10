#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Feb  5 14:43:26 2025

@author: syaoran
"""

# change tabula to tabula_middle_padding to test middle padding method
from tabula import Tabula 
import pandas as pd
import torch

import logging
logging.basicConfig(level=logging.DEBUG, 
                    format='%(levelname)s: %(message)s')
#%%
data = pd.read_csv("/media/syaoran/RAID/IVIG/CTAB-GAN/Real_Datasets/smoted_data.csv")
feature_cols = ['入院时发热天数', '年龄', '性别1男0女', '发热5天以上，抗生素治疗无效1是0否', '结膜充血', '口唇改变', '四肢',
       '皮疹', '淋巴结', '是否有消化系统症状0无1有', '是否有神经系统症状0无1有', '是否有呼吸系统表现0无1有',
       '是否有肌肉系统表现0无1有', '小便常规0正常1不正常', '丙球前的实验室检查为发热的第几天', '丙球冲击前WBC1', 'Lym1',
       'ANC1', 'RBC1', 'HGB1', 'PLT1', 'HCT1', 'RDW-CV1', 'RDW-SD1', 'PDW1',
       'MPV1', 'P-LCR1', 'PCT1', 'CRP1', 'ESR1', 'ALT', 'AST', 'TB', 'ALB',
       'UN', 'Cr', 'K', 'Na', '首次IVIG使用为发热第几天']

categorical_cols = [
    '性别1男0女','发热5天以上，抗生素治疗无效1是0否','结膜充血','口唇改变','四肢','皮疹','淋巴结','是否有消化系统症状0无1有',
    '是否有神经系统症状0无1有','是否有呼吸系统表现0无1有','是否有肌肉系统表现0无1有','是否有泌尿生殖系统表现0无1有',
    '丙球前的实验室检查为发热的第几天','是否有肌肉系统表现0无1有','小便常规0正常1不正常','IVIG抵抗1是0否']

numerical_cols = ['首次IVIG使用为发热第几天','CRP1','P-LCR1','ALT','RDW-SD1','TB','年龄','HCT1','RDW-CV1','Cr',
                  'PDW1','UN','Na','ALB','ESR1','入院时发热天数','HGB1','MPV1','PLT1','ANC1','丙球冲击前WBC1',
                  'Lym1','RBC1','AST','PCT1','K']

target_col = 'IVIG抵抗1是0否'

model = Tabula(llm='distilgpt2', 
               experiment_dir = "IVIG_training",
               batch_size=32, epochs=400, 
               categorical_columns = categorical_cols)
#%%
# model.model.load_state_dict(torch.load("pretrained-model/adult_king_insurance_intrusion_covtype_pretrained.pt"), strict=False)
model.fit(data)

#%%
torch.save(model.model.state_dict(), "insurance_training/model_400epoch.pt")

#%%
import torch
model.model.load_state_dict(torch.load("insurance_training/model_400epoch.pt"), strict=False)

#%%
synthetic_data = model.sample(n_samples=1338)
# synthetic_data.to_csv("insurance_400epoch.csv", index=False)
