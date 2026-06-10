import torch
import torch.nn as nn
from config import Config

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

    def build_projections(self, feature_names, numeric_features, categorical_features):
        for name in feature_names:
            if name in numeric_features:
                self.numeric_projections[name] = nn.Linear(1, self.units)
            else:
                vocab_size = len(categorical_features[name])
                self.embedding_layers[name] = nn.Embedding(vocab_size, self.units)

    def forward(self, features):
        projected = []
        for name, x in features.items():
            x = x.to(next(self.parameters()).device)
            
            if name in self.numeric_projections:
                x = x.unsqueeze(-1)
                proj = self.numeric_projections[name](x)
            else:
                vocab_size = len(Config.CATEGORICAL_FEATURES_WITH_VOCABULARY[name])
                x = x.long().clamp(0, vocab_size-1)
                proj = self.embedding_layers[name](x)
            projected.append(proj)
        
        concat = torch.stack(projected, dim=1)
        
        v = self.grn_concat(concat.mean(dim=1))
        attn_weights = self.softmax(v).unsqueeze(-1)
        
        processed_features = []
        for i in range(self.num_features):
            processed_features.append(
                self.grns[i](concat[:, i, :]).unsqueeze(1))
        processed = torch.cat(processed_features, dim=1)
        
        return torch.sum(attn_weights * processed, dim=1)