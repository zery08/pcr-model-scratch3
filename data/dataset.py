import torch
from torch.utils.data import Dataset, DataLoader

class SPASDataset(Dataset):
    def __init__(self, data_list, is_train=True):
        """
        데이터 단위: incoming_id 기준의 step 시퀀스 + 예측 조건
        
        data_list 안의 데이터 양식 예시 (dict):
        {
            'incoming_id': str,
            # Sequence Features
            'step_name': [int],           # vocab indexing 됨 (UNK 포함)
            'state_value': [float],       # 정규화/스케일링 됨
            'step_global_pos': [int],     # positional feature 용도
            'param_mat': [[float]],       # 정규화/스케일링 됨
            
            # Condition Features
            'spas_item_id': int,          # categorical embedding
            'wl_id': int,                 # categorical embedding
            'wf_loc_id': int,             # categorical embedding
            'wf_loc_x': float,            # 정규화 됨
            'wf_loc_y': float,            # 정규화 됨
            
            # Target Features
            'y_value': float,             # 예측 타겟
            'y_mask': int or bool         # 타겟 유효성 (있으면 1, 없으면 0)
        }
        """
        self.data = data_list
        self.is_train = is_train

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        
        # Sequence tensors
        step_name = torch.tensor(item['step_name'], dtype=torch.long)
        state_value = torch.tensor(item['state_value'], dtype=torch.float32)
        step_global_pos = torch.tensor(item['step_global_pos'], dtype=torch.long)
        param_mat = torch.tensor(item['param_mat'], dtype=torch.float32)
        
        # Condition tensors
        cond = {
            'spas_item_id': torch.tensor(item['spas_item_id'], dtype=torch.long),
            'wl_id': torch.tensor(item['wl_id'], dtype=torch.long),
            'wf_loc_id': torch.tensor(item['wf_loc_id'], dtype=torch.long),
            'wf_loc_x': torch.tensor(item['wf_loc_x'], dtype=torch.float32),
            'wf_loc_y': torch.tensor(item['wf_loc_y'], dtype=torch.float32)
        }
        
        # Target tensors (추론 시 값이 없을 수 있음)
        target = {
            'y_value': torch.tensor(item.get('y_value', 0.0), dtype=torch.float32),
            'y_mask': torch.tensor(item.get('y_mask', 0), dtype=torch.float32)
        }
        
        return {
            'step_name': step_name,
            'state_value': state_value,
            'step_global_pos': step_global_pos,
            'param_mat': param_mat,
            'cond': cond,
            'target': target
        }


class SPASCollator:
    def __init__(self, pad_token_id=0, mask_token_id=1, max_seq_len=512, msm_prob=0.0):
        """
        패딩 처리 및 SSL(Masked Step Modeling)용 마스킹을 수행하는 Collate 함수
        
        Args:
            pad_token_id: 패딩 토큰 ID (보통 0)
            mask_token_id: MSM 시 치환할 MASK 토큰 ID (vocab에 정의된 특수 토큰)
            max_seq_len: 시퀀스 최대 길이 제한
            msm_prob: Masked Step Modeling(MSM) 시 마스킹할 확률 (Stage A용). 0보다 크면 마스킹 적용
        """
        self.pad_token_id = pad_token_id
        self.mask_token_id = mask_token_id
        self.max_seq_len = max_seq_len
        self.msm_prob = msm_prob
        
    def __call__(self, batch):
        # 시퀀스 길이 최대값 구하기 (max_seq_len 이하로 제한)
        seq_lens = [min(len(item['step_name']), self.max_seq_len) for item in batch]
        max_batch_len = max(seq_lens)
        
        # 패딩 처리할 텐서 리스트 
        step_names, state_values, step_global_poses, param_mats, step_masks = [], [], [], [], []
        
        for item, seq_len in zip(batch, seq_lens):
            # 최대 길이에 맞춰 자르기
            sn = item['step_name'][:seq_len]
            sv = item['state_value'][:seq_len]
            sgp = item['step_global_pos'][:seq_len]
            pm = item['param_mat'][:seq_len]
            
            # 패딩 개수 계산
            pad_len = max_batch_len - seq_len
            
            # 패딩 처리
            if pad_len > 0:
                sn = torch.cat([sn, torch.full((pad_len,), self.pad_token_id, dtype=torch.long)])
                sv = torch.cat([sv, torch.zeros(pad_len, dtype=torch.float32)])
                sgp = torch.cat([sgp, torch.zeros(pad_len, dtype=torch.long)])
                
                param_pad_shape = (pad_len, pm.size(-1)) if pm.dim() > 1 else (pad_len,)
                pm = torch.cat([pm, torch.zeros(param_pad_shape, dtype=torch.float32)])
                
                sm = torch.cat([torch.ones(seq_len, dtype=torch.bool), torch.zeros(pad_len, dtype=torch.bool)])
            else:
                sm = torch.ones(seq_len, dtype=torch.bool)
                
            step_names.append(sn)
            state_values.append(sv)
            step_global_poses.append(sgp)
            param_mats.append(pm)
            step_masks.append(sm)
            
        # 텐서 스택
        step_names = torch.stack(step_names)
        state_values = torch.stack(state_values)
        step_global_poses = torch.stack(step_global_poses)
        param_mats = torch.stack(param_mats)
        step_masks = torch.stack(step_masks) # True: Valid, False: Pad
        
        # MSM (Masked Step Modeling) 처리 (Stage A)
        msm_labels = None
        if self.msm_prob > 0.0:
            # 원본 토큰 백업 (손실함수 계산용)
            msm_labels = step_names.clone()
            
            # 확률 기반 마스크 행렬 생성
            probability_matrix = torch.full(step_names.shape, self.msm_prob)
            probability_matrix.masked_fill_(~step_masks, value=0.0) # 패딩 토큰은 마스킹 대상에서 제외
            
            masked_indices = torch.bernoulli(probability_matrix).bool()
            
            # 추출된 index를 MASK 토큰으로 치환
            step_names[masked_indices] = self.mask_token_id
            
            # 손실(Loss) 계산 시 Masking 되지 않은 부분은 무시(-100은 CrossEntropyLoss ignore_index)
            msm_labels[~masked_indices] = -100

        # Condition & Targets 병합
        conds = {
            'spas_item_id': torch.stack([item['cond']['spas_item_id'] for item in batch]),
            'wl_id': torch.stack([item['cond']['wl_id'] for item in batch]),
            'wf_loc_id': torch.stack([item['cond']['wf_loc_id'] for item in batch]),
            'wf_loc_x': torch.stack([item['cond']['wf_loc_x'] for item in batch]),
            'wf_loc_y': torch.stack([item['cond']['wf_loc_y'] for item in batch]),
        }
        
        targets = {
            'y_value': torch.stack([item['target']['y_value'] for item in batch]),
            'y_mask': torch.stack([item['target']['y_mask'] for item in batch]),
        }
        
        return {
            'x_seq': {
                'step_name': step_names,              # (B, L)
                'state_value': state_values,          # (B, L)
                'step_global_pos': step_global_poses, # (B, L)
                'param_mat': param_mats,              # (B, L, F)
                'step_mask': step_masks,              # (B, L)
            },
            'cond': conds,                            # (Condition Features)
            'target': targets,                        # (Target Features)
            'msm_labels': msm_labels                  # (SSL target, -100 is ignored)
        }

def get_dataloaders(train_data, valid_data=None, batch_size=32, msm_prob=0.15, mask_token_id=1, num_workers=4):
    """
    학습 및 검증용 DataLoader를 반환하는 Helper 함수
    """
    train_dataset = SPASDataset(train_data, is_train=True)
    train_collate_fn = SPASCollator(msm_prob=msm_prob, mask_token_id=mask_token_id)
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True, 
        collate_fn=train_collate_fn,
        num_workers=num_workers
    )
    
    valid_loader = None
    if valid_data is not None:
        valid_dataset = SPASDataset(valid_data, is_train=False)
        # 검증 시에는 마스킹 확률 0으로 평가
        valid_collate_fn = SPASCollator(msm_prob=0.0, mask_token_id=mask_token_id)
        valid_loader = DataLoader(
            valid_dataset,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=valid_collate_fn,
            num_workers=num_workers
        )
        
    return train_loader, valid_loader
