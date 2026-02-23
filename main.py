import torch
import torch.optim as optim
from data.dataset import get_dataloaders
from models.model import SPASBackbone, SPASConditionEncoder, SPASModel
from train import train_ssl_pretrain, train_supervised_finetune, evaluate_model

def get_dummy_data(num_samples=100, is_train=True):
    import random
    data = []
    for i in range(num_samples):
        seq_len = random.randint(5, 20)
        item = {
            'incoming_id': f'inc_{i}',
            'step_name': [random.randint(2, 99) for _ in range(seq_len)], # 0, 1은 특수 토큰 예약
            'state_value': [random.random() for _ in range(seq_len)],
            'step_global_pos': list(range(seq_len)),
            'param_mat': [[random.random() for _ in range(10)] for _ in range(seq_len)],
            
            'spas_item_id': random.randint(0, 49),
            'wl_id': random.randint(0, 19),
            'wf_loc_id': random.randint(0, 8),
            'wf_loc_x': random.uniform(-1, 1),
            'wf_loc_y': random.uniform(-1, 1),
        }
        
        # Valid y_value for all train, some valid/invalid logic can be added
        item['y_value'] = random.random() * 10.0
        item['y_mask'] = 1.0 # 전부 유효하다고 가정
            
        data.append(item)
    return data

def main():
    print("1. 데이터 준비")
    train_data = get_dummy_data(200)
    valid_data = get_dummy_data(40)
    test_data = get_dummy_data(40)
    
    # DataLoader (Stage A 용은 msm_prob=0.15 설정)
    train_loader, valid_loader = get_dataloaders(
        train_data, valid_data, batch_size=16, msm_prob=0.15, mask_token_id=1
    )
    _, test_loader = get_dataloaders(
        train_data, test_data, batch_size=16, msm_prob=0.0
    )

    print("2. 모델 생성")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    vocab_size = 100 # 임의 크기
    cond_vocab_sizes = {'spas_item_id': 50, 'wl_id': 20, 'wf_loc_id': 10}
    
    backbone = SPASBackbone(vocab_size=vocab_size, d_model=128, param_dim=10)
    cond_encoder = SPASConditionEncoder(cond_vocab_sizes=cond_vocab_sizes, d_cond=64)
    model = SPASModel(backbone, cond_encoder, d_model=128, d_cond_out=128)
    model.to(device)
    
    print("\n" + "="*50)
    print("   Stage A: SSL Pretraining (Masked Step Modeling)   ")
    print("="*50)
    optimizer_ssl = optim.Adam(model.parameters(), lr=1e-3)
    train_ssl_pretrain(
        model=model, 
        dataloader=train_loader, 
        optimizer=optimizer_ssl, 
        device=device, 
        epochs=3, 
        use_contrastive=False
    )
    
    # MSM 후에는 마스킹을 사용하지 않는 Dataloader를 다시 구성하여 학습하는 것이 좋습니다.
    # get_dataloaders() 내부에서 is_train=True일 때 msm 적용하므로,
    # Stage B에서는 msm_prob=0.0으로 재구성합니다.
    print("\n>> 재구성 DataLoader for Stage B (msm_prob=0.0)")
    train_loader_stage_b, _ = get_dataloaders(
        train_data, None, batch_size=16, msm_prob=0.0, mask_token_id=1
    )
    
    print("\n" + "="*50)
    print("   Stage B: Supervised Fine-tuning   ")
    print("="*50)
    optimizer_ft = optim.Adam(model.parameters(), lr=5e-4) # 더 작은 lr
    train_supervised_finetune(
        model=model,
        train_loader=train_loader_stage_b,
        valid_loader=valid_loader,
        optimizer=optimizer_ft,
        device=device,
        epochs=5
    )
    
    print("\n" + "="*50)
    print("   Stage C: Evaluation   ")
    print("="*50)
    evaluate_model(model, test_loader, device)
    
    print("\n>> 전체 프로세스 검증 완료!")

if __name__ == '__main__':
    main()
