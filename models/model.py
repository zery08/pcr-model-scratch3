import torch
import torch.nn as nn
import math

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, step_global_pos):
        # step_global_pos: (B, L)
        # Returns: (B, L, D)
        return self.pe[step_global_pos]

class SPASBackbone(nn.Module):
    def __init__(self, vocab_size, d_model=128, nhead=4, num_layers=3, dim_feedforward=256, dropout=0.1, param_dim=10):
        super(SPASBackbone, self).__init__()
        
        self.d_model = d_model
        
        # 1. Step-level Input Embedding
        self.step_name_emb = nn.Embedding(vocab_size, d_model)
        self.state_value_proj = nn.Sequential(
            nn.Linear(1, d_model // 2),
            nn.ReLU(),
            nn.Linear(d_model // 2, d_model)
        )
        self.param_mat_proj = nn.Sequential(
            nn.Linear(param_dim, d_model // 2),
            nn.ReLU(),
            nn.Linear(d_model // 2, d_model)
        )
        self.pos_encoding = PositionalEncoding(d_model)
        
        # 임베딩 결합을 위한 Projection
        self.input_proj = nn.Sequential(
            nn.Linear(d_model * 3, d_model),
            nn.LayerNorm(d_model),
            nn.Dropout(dropout)
        )
        
        # 2. Sequence Encoder (Transformer)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, 
            nhead=nhead, 
            dim_feedforward=dim_feedforward, 
            dropout=dropout, 
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
    def forward(self, x_seq):
        """
        x_seq:
          - step_name: (B, L)
          - state_value: (B, L)
          - step_global_pos: (B, L)
          - param_mat: (B, L, F)
          - step_mask: (B, L) (True: valid, False: pad)
        """
        step_name = x_seq['step_name']
        state_value = x_seq['state_value'].unsqueeze(-1) # (B, L, 1)
        step_global_pos = x_seq['step_global_pos']
        param_mat = x_seq['param_mat']
        step_mask = x_seq['step_mask']
        
        # Embeddings
        sn_emb = self.step_name_emb(step_name)             # (B, L, D)
        sv_emb = self.state_value_proj(state_value)        # (B, L, D)
        pm_emb = self.param_mat_proj(param_mat)            # (B, L, D)
        pos_emb = self.pos_encoding(step_global_pos)       # (B, L, D)
        
        # Combine embeddings (Concat -> Linear)
        combined_emb = torch.cat([sn_emb, sv_emb, pm_emb], dim=-1) # (B, L, 3D)
        x = self.input_proj(combined_emb)                  # (B, L, D)
        
        # Add positional encoding
        x = x + pos_emb
        
        # Transformer 인코더의 src_key_padding_mask는 패딩 위치가 True여야 함
        # 현재 step_mask는 유효데이터가 True 이므로 반전(~)시켜 입력
        padding_mask = ~step_mask
        
        # (B, L, D)
        z_recipe_seq = self.transformer_encoder(x, src_key_padding_mask=padding_mask)
        
        return z_recipe_seq

class SPASConditionEncoder(nn.Module):
    def __init__(self, cond_vocab_sizes, d_cond=64, dropout=0.1):
        """
        cond_vocab_sizes: dict e.g., {'spas_item_id': 100, 'wl_id': 50, 'wf_loc_id': 10}
        """
        super(SPASConditionEncoder, self).__init__()
        
        # Categorical Embeddings
        self.spas_item_emb = nn.Embedding(cond_vocab_sizes['spas_item_id'], d_cond)
        self.wl_emb = nn.Embedding(cond_vocab_sizes['wl_id'], d_cond)
        self.wf_loc_emb = nn.Embedding(cond_vocab_sizes['wf_loc_id'], d_cond)
        
        # Continuous Positional Projection
        self.loc_xy_proj = nn.Sequential(
            nn.Linear(2, d_cond),
            nn.ReLU()
        )
        
        # 조건 벡터 결합 후 처리
        self.cond_proj = nn.Sequential(
            nn.Linear(d_cond * 4, d_cond * 2),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        self.out_dim = d_cond * 2
        
    def forward(self, cond):
        item_emb = self.spas_item_emb(cond['spas_item_id'])
        wl_emb = self.wl_emb(cond['wl_id'])
        loc_emb = self.wf_loc_emb(cond['wf_loc_id'])
        
        xy = torch.stack([cond['wf_loc_x'], cond['wf_loc_y']], dim=-1) # (B, 2)
        xy_emb = self.loc_xy_proj(xy)
        
        # Concat all condition features
        z_cond = torch.cat([item_emb, wl_emb, loc_emb, xy_emb], dim=-1)
        z_cond = self.cond_proj(z_cond) # (B, out_dim)
        
        return z_cond

class SPASModel(nn.Module):
    def __init__(self, backbone, condition_encoder, d_model=128, d_cond_out=128, dropout=0.1):
        super(SPASModel, self).__init__()
        self.backbone = backbone
        self.condition_encoder = condition_encoder
        
        # 3. Regression Head
        self.regression_head = nn.Sequential(
            nn.Linear(d_model + d_cond_out, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )
        
        # SSL Head: Masked Step Modeling (MSM)을 위한 추가 Head
        self.msm_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
            nn.Linear(d_model, backbone.step_name_emb.num_embeddings)
        )
        
    def forward(self, x_seq, cond=None, return_msm=False):
        """
        - return_msm: True이면 SSL Pretrain을 위한 MSM 토큰 예측값(logits) 반환
        """
        # (B, L, D)
        z_recipe_seq = self.backbone(x_seq)
        
        if return_msm:
            msm_logits = self.msm_head(z_recipe_seq)
            return msm_logits
            
        if cond is None:
            raise ValueError("Regression Task requires condition features.")
            
        # condition: (B, C)
        z_cond = self.condition_encoder(cond)
        
        # 시퀀스의 표현 벡터 추출 - (CLS 토큰 대신 Mean Pooling 사용)
        step_mask = x_seq['step_mask'].unsqueeze(-1).float() # (B, L, 1)
        z_recipe_pooled = (z_recipe_seq * step_mask).sum(dim=1) / (step_mask.sum(dim=1) + 1e-9) # (B, D)
        
        # Concat [z_recipe ; z_cond]
        z_combined = torch.cat([z_recipe_pooled, z_cond], dim=-1) # (B, D + C)
        
        # Regression
        y_pred = self.regression_head(z_combined) # (B, 1)
        
        return y_pred.squeeze(-1)
