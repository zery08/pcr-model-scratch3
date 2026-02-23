import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from tqdm import tqdm

def masked_huber_loss(y_pred, y_true, y_mask, delta=1.0):
    """
    Masked Huber Loss (Smooth L1 Loss)
    y_mask가 1인 (유효한) 타겟에 대해서만 손실을 계산합니다.
    """
    loss = F.huber_loss(y_pred, y_true, delta=delta, reduction='none')
    # loss: (B,)
    # y_mask: (B,)
    masked_loss = loss * y_mask
    
    # 마스크합이 0일 경우 대비 (ZeroDivisionError 방지)
    mask_sum = y_mask.sum()
    if mask_sum > 0:
        return masked_loss.sum() / mask_sum
    else:
        return torch.tensor(0.0, device=y_pred.device, requires_grad=True)

def info_nce_loss(z1, z2, temperature=0.1):
    """
    SimCSE 스타일의 간단한 Contrastive Learning (InfoNCE) Loss
    동일 데이터에 대해 Dropout 등으로 다르게 나온 표상을 Positive Pair로 간주
    z1, z2: (B, D)
    """
    b = z1.size(0)
    # 정규화
    z1 = F.normalize(z1, dim=-1)
    z2 = F.normalize(z2, dim=-1)
    
    # Cosine Similarity Matrix (B, B)
    logits = torch.matmul(z1, z2.T) / temperature
    
    # 대각선이 Positive Pair (i == j)
    labels = torch.arange(b, device=z1.device)
    loss = F.cross_entropy(logits, labels)
    
    return loss

def train_ssl_pretrain(model, dataloader, optimizer, device, epochs=5, use_contrastive=False):
    """
    Stage A: SSL Pretrain Loop
    Masked Step Modeling (MSM) 중심으로 학습합니다.
    """
    model.train()
    
    # MSM용 CrossEntropyLoss (ignore_index=-100 설정)
    msm_criterion = nn.CrossEntropyLoss(ignore_index=-100)
    
    for epoch in range(epochs):
        epoch_loss = 0.0
        progress_bar = tqdm(dataloader, desc=f"Stage A [Epoch {epoch+1}/{epochs}]")
        
        for batch in progress_bar:
            # Move data to device
            x_seq = {k: v.to(device) for k, v in batch['x_seq'].items()}
            msm_labels = batch['msm_labels'].to(device)
            
            optimizer.zero_grad()
            
            # Forward pass: 모델에서 MSM Logits 받기 (return_msm=True)
            msm_logits = model(x_seq, return_msm=True) # (B, L, Vocab)
            
            # Loss 계산 (차원 조정 B*L)
            vocab_size = msm_logits.size(-1)
            loss_msm = msm_criterion(msm_logits.view(-1, vocab_size), msm_labels.view(-1))
            
            total_loss = loss_msm
            
            # Contrastive Learning (SimCSE 방식) - 사용 시
            if use_contrastive:
                # Dropout이 유지된 상태로 한 번 더 forward
                z1 = model.backbone(x_seq)
                z2 = model.backbone(x_seq)
                
                # Pooling (Mean)
                step_mask = x_seq['step_mask'].unsqueeze(-1).float()
                z1_pool = (z1 * step_mask).sum(dim=1) / (step_mask.sum(dim=1) + 1e-9)
                z2_pool = (z2 * step_mask).sum(dim=1) / (step_mask.sum(dim=1) + 1e-9)
                
                loss_cl = info_nce_loss(z1_pool, z2_pool)
                # λ 값 조정 필요
                total_loss = total_loss + 0.1 * loss_cl
            
            total_loss.backward()
            optimizer.step()
            
            epoch_loss += total_loss.item()
            progress_bar.set_postfix({'loss': f"{total_loss.item():.4f}"})
            
        print(f"Epoch {epoch+1} / {epochs} - Average SSL Loss: {epoch_loss / len(dataloader):.4f}")

def train_supervised_finetune(model, train_loader, valid_loader, optimizer, device, epochs=10):
    """
    Stage B: Supervised Fine-tune Loop
    - Backbone + Condition Encoder + Regression Head 전체 학습
    """
    for epoch in range(epochs):
        # 1. Training
        model.train()
        train_loss = 0.0
        
        progress_bar = tqdm(train_loader, desc=f"Stage B Train [Epoch {epoch+1}/{epochs}]")
        for batch in progress_bar:
            x_seq = {k: v.to(device) for k, v in batch['x_seq'].items()}
            cond = {k: v.to(device) for k, v in batch['cond'].items()}
            target = {k: v.to(device) for k, v in batch['target'].items()}
            
            optimizer.zero_grad()
            
            y_pred = model(x_seq, cond=cond, return_msm=False)
            
            y_true = target['y_value']
            y_mask = target['y_mask']
            
            # Masked Huber Loss
            loss = masked_huber_loss(y_pred, y_true, y_mask)
            
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            progress_bar.set_postfix({'loss': f"{loss.item():.4f}"})
            
        avg_train_loss = train_loss / len(train_loader)
        
        # 2. Validation
        if valid_loader is not None:
            model.eval()
            valid_loss = 0.0
            total_mae = 0.0
            valid_samples = 0
            
            with torch.no_grad():
                for batch in valid_loader:
                    x_seq = {k: v.to(device) for k, v in batch['x_seq'].items()}
                    cond = {k: v.to(device) for k, v in batch['cond'].items()}
                    target = {k: v.to(device) for k, v in batch['target'].items()}
                    
                    y_pred = model(x_seq, cond=cond, return_msm=False)
                    y_true = target['y_value']
                    y_mask = target['y_mask']
                    
                    loss = masked_huber_loss(y_pred, y_true, y_mask)
                    valid_loss += loss.item()
                    
                    # Compute MAE for evaluation
                    abs_err = torch.abs(y_pred - y_true) * y_mask
                    total_mae += abs_err.sum().item()
                    valid_samples += y_mask.sum().item()
                    
            avg_valid_loss = valid_loss / len(valid_loader)
            mae = total_mae / valid_samples if valid_samples > 0 else 0.0
            print(f"Epoch {epoch+1} - Train Loss(Huber): {avg_train_loss:.4f} | Valid Loss: {avg_valid_loss:.4f} | Valid MAE: {mae:.4f}")
        else:
            print(f"Epoch {epoch+1} - Train Loss: {avg_train_loss:.4f}")

def evaluate_model(model, test_loader, device):
    """
    Stage C: 평가/비교 리포트 용도 (평가 지표 계산용)
    """
    model.eval()
    total_mae = 0.0
    total_mse = 0.0
    valid_samples = 0
    
    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Evaluation"):
            x_seq = {k: v.to(device) for k, v in batch['x_seq'].items()}
            cond = {k: v.to(device) for k, v in batch['cond'].items()}
            target = {k: v.to(device) for k, v in batch['target'].items()}
            
            y_pred = model(x_seq, cond=cond, return_msm=False)
            y_true = target['y_value']
            y_mask = target['y_mask']
            
            # Error metrics
            abs_err = torch.abs(y_pred - y_true) * y_mask
            sq_err = torch.square(y_pred - y_true) * y_mask
            
            total_mae += abs_err.sum().item()
            total_mse += sq_err.sum().item()
            valid_samples += y_mask.sum().item()
            
    mae = total_mae / valid_samples if valid_samples > 0 else 0.0
    mse = total_mse / valid_samples if valid_samples > 0 else 0.0
    rmse = mse ** 0.5
    
    print("="*40)
    print(f"Final Evaluation Results:")
    print(f"MAE:  {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print("="*40)
    
    return {'mae': mae, 'rmse': rmse}
