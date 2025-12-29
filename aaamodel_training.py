import torch
import torch.optim as optim
import torch.nn as nn
import torch.nn.utils.prune as prune
from torch.utils.data import DataLoader
from tqdm import tqdm
import os
import sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from torchvision import transforms
import json
import logging
import time
from resnet import resnet18

sheep_dir = os.path.dirname(os.path.abspath(__file__))
train_dir = os.path.join(sheep_dir, "train")
if train_dir not in sys.path:
    sys.path.insert(0, train_dir)

from cattle_depth_dataset import CattleDepthDataset
from config import Config

DEFAULT_MODEL_DIR = os.path.join("model", "dense_model")
DEFAULT_LOG_SUBDIR = "aaamodel"

def _resolve_path(base_dir: str, user_path: str) -> str:
    p = Path(user_path)
    if p.is_absolute():
        return str(p)
    return str(Path(base_dir) / p)

# 配置logging
def setup_logging(log_dir):
    log_file = os.path.join(log_dir, 'training.log')
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )

def calculate_metrics(pred_weights, true_weights):
    """计算评估指标"""
    pred = pred_weights.cpu().numpy()
    true = true_weights.cpu().numpy()
    
    # 计算 MAE
    mae = np.mean(np.abs(pred - true))
    
    # 计算 MAPE（添加epsilon防止除零）
    epsilon = 1e-7
    mape = np.mean(np.abs((pred - true) / (true + epsilon))) * 100
    
    # 计算 R2
    ss_tot = np.sum((true - true.mean()) ** 2)
    ss_res = np.sum((true - pred) ** 2)
    r2 = 1 - (ss_res / ss_tot)
    
    return mae, mape, r2

def count_parameters(model):
    """统计模型参数量"""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_params, trainable_params

def plot_metrics_curves(train_metrics, val_metrics, save_path):
    """绘制指标曲线"""
    import matplotlib.pyplot as plt
    
    metrics_names = ['MAE', 'MAPE', 'R2']
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    for i, metric_name in enumerate(metrics_names):
        axes[i].plot(train_metrics[metric_name], label='Train')
        axes[i].plot(val_metrics[metric_name], label='Validation')
        axes[i].set_title(f'{metric_name} over epochs')
        axes[i].set_xlabel('Epoch')
        axes[i].set_ylabel(metric_name)
        axes[i].legend()
    
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    logging.info(f"Metrics curves saved at {save_path}")

def plot_loss_curve(train_losses, test_losses, log_dir):
    log_dir_path = os.path.dirname(log_dir) if os.path.basename(log_dir) else log_dir
    if not os.path.exists(log_dir_path):
        os.makedirs(log_dir_path)
    
    # Save loss curve as an image
    # 将损失曲线保存为图片
    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label='Train Loss')
    plt.plot(test_losses, label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.title('Training and Validation Loss')
    plt.grid(True)
    plt.savefig(log_dir)
    plt.close()
    logging.info(f"Loss curve saved at {log_dir}")

def plot_training_speed(epoch_times, save_path):
    """绘制训练速度曲线"""
    plt.figure(figsize=(10, 5))
    plt.plot(range(1, len(epoch_times) + 1), epoch_times, marker='o', linestyle='-', color='b')
    plt.xlabel('Epoch')
    plt.ylabel('Training Time (seconds)')
    plt.title('Training Time per Epoch')
    plt.grid(True)
    plt.savefig(save_path)
    plt.close()
    logging.info(f"Training speed curve saved at {save_path}")

def plot_parameter_distribution(model, save_path):
    """绘制模型参数分布直方图"""
    params = []
    for p in model.parameters():
        if p.requires_grad:
            params.extend(p.detach().cpu().numpy().flatten())
    
    plt.figure(figsize=(10, 6))
    plt.hist(params, bins=100, alpha=0.7, color='blue')
    plt.xlabel('Parameter Value')
    plt.ylabel('Frequency')
    plt.title('Distribution of Model Parameters')
    plt.grid(True)
    plt.savefig(save_path)
    plt.close()
    logging.info(f"Parameter distribution plot saved at {save_path}")




if __name__ == '__main__':
    cfg = Config()
    if not os.path.isabs(cfg.train_data_path):
        cfg.train_data_path = os.path.join(sheep_dir, cfg.train_data_path)
    if not os.path.isabs(cfg.val_data_path):
        cfg.val_data_path = os.path.join(sheep_dir, cfg.val_data_path)
    if not os.path.isabs(cfg.test_data_path):
        cfg.test_data_path = os.path.join(sheep_dir, cfg.test_data_path)

    cfg.log_dir = _resolve_path(sheep_dir, os.path.join(cfg.log_dir, DEFAULT_LOG_SUBDIR))
    model_dir = _resolve_path(sheep_dir, DEFAULT_MODEL_DIR)

    # 创建必要的目录
    os.makedirs(cfg.log_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)
    setup_logging(cfg.log_dir)

    experiment_config = {
        'training_params': {
            'batch_size': cfg.batch_size,
            'learning_rate': cfg.learning_rate,
            'epochs': cfg.epochs,
        }
    }
    with open(os.path.join(cfg.log_dir, 'experiment_config.json'), 'w') as f:
        json.dump(experiment_config, f, indent=4)

    # Data preparation
    # 数据准备
    data_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # 分别加载训练集、验证集和测试集
    train_dataset = CattleDepthDataset(path_list_file=cfg.train_data_path, transform=data_transform, config=cfg)
    val_dataset = CattleDepthDataset(path_list_file=cfg.val_data_path, transform=data_transform, config=cfg)
    test_dataset = CattleDepthDataset(path_list_file=cfg.test_data_path, transform=data_transform, config=cfg)

    train_loader = DataLoader(train_dataset, batch_size=cfg.batch_size, shuffle=True, drop_last=True, num_workers=12)
    val_loader = DataLoader(val_dataset, batch_size=cfg.batch_size, shuffle=False, drop_last=True, num_workers=12)
    test_loader = DataLoader(test_dataset, batch_size=cfg.batch_size, shuffle=False, num_workers=12)

    calib_size = min(256, len(val_dataset))
    calib_indices = np.random.choice(len(val_dataset), size=calib_size, replace=False)
    calib_subset = torch.utils.data.Subset(val_dataset, calib_indices)
    calib_loader = DataLoader(calib_subset, batch_size=cfg.batch_size, shuffle=False, num_workers=12)

    # 使用所有可用的GPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.device_count() > 1:
        logging.info(f"Using {torch.cuda.device_count()} GPUs!")

    # 初始化模型
    # model = alexnet(num_classes=1)              
    # model=convnext_large(num_classes=1)               # convnext_large, convnext_small
    # model=densenet121(num_classes=1)                  # densenet121, densenet201
    # model=efficientnet_b0(num_classes=1)
    # model=GoogLeNet(num_classes=1)
    # model=MobileNetV2(num_classes=1)
    # model=mobilenet_v3_large(num_classes=1)
    # model=create_regnet(num_classes=1)
    model=resnet18(num_classes=1)                     # resnet50, resnet18, resnet34
    # model=shufflenet_v2_x1_0(num_classes=1)
    # model=vgg16_bn(num_classes=1)                          # vgg19
    # model=create_regnet(model_name="RegNetX_200MF", num_classes=1)   # regnetx_800mf, RegNetX_200MF

    # 统计模型参数量
    total_params, trainable_params = count_parameters(model)
    logging.info(f"Model Parameters: Total={total_params:,}, Trainable={trainable_params:,}")
    logging.info(f"Model Parameters (MB): Total={total_params * 4 / (1024**2):.2f}, Trainable={trainable_params * 4 / (1024**2):.2f}")
    
    # 绘制参数分布图
    plot_parameter_distribution(model, os.path.join(cfg.log_dir, 'parameter_distribution.png'))

    if torch.cuda.device_count() > 1:
        model = torch.nn.DataParallel(model)
    model.to(device)

    dense_dir = model_dir
    dense_model_path = os.path.join(dense_dir, 'resnet18_dense.pth')
    loaded_dense = False
    if os.path.exists(dense_model_path):
        ckpt = torch.load(dense_model_path, map_location=device)
        state = ckpt.get('model_state_dict', ckpt)
        model.load_state_dict(state, strict=False)
        loaded_dense = True
        logging.info(f"Loaded existing dense model from {dense_model_path}, skip training.")

    optimizer = optim.AdamW(model.parameters(), lr=cfg.learning_rate)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)
    criterion = torch.nn.MSELoss()

    # 初始化指标记录器
    train_losses = []
    val_losses = []
    train_metrics = {'MAE': [], 'MAPE': [], 'R2': []}
    val_metrics = {'MAE': [], 'MAPE': [], 'R2': []}
    epoch_times = []  # 记录每个epoch的训练时间

    # 初始化早停相关变量
    best_val_loss = float('inf')
    patience_counter = 0



    # # 极简前向/反向，测试
    # model = GoogLeNet(num_classes=1).to(device)
    # x = torch.randn(4, 3, 224, 224, device=device)  # 模拟输入
    # y = torch.randn(4, device=device)               # 模拟标签

    # logits, aux1, aux2 = model(x)
    # loss0 = criterion(logits.view(-1), y)
    # loss1 = criterion(aux1.view(-1), y)
    # loss2 = criterion(aux2.view(-1), y)
    # loss=0.6*loss0 + 0.2*loss1 + 0.2*loss2

    # optimizer.zero_grad()

    # loss.backward()  
    # optimizer.step()



    # Training loop
    # 训练循环
    if not loaded_dense:
        for epoch in range(cfg.epochs):
            # 记录epoch开始时间
            epoch_start_time = time.time()
            
            # Training phase
            model.train()
            running_loss = 0.0
            all_train_preds = []
            all_train_targets = []

            for images, weights in tqdm(train_loader, desc=f"Epoch {epoch+1}/{cfg.epochs}", leave=False):
                images, weights = images.to(device), weights.to(device)
                optimizer.zero_grad()

                outputs = model(images)
                loss = criterion(outputs.squeeze(), weights)

                loss.backward()

                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                optimizer.step()
                running_loss += loss.item()

                all_train_preds.append(outputs.squeeze().detach())
                all_train_targets.append(weights)

            epoch_time = time.time() - epoch_start_time
            epoch_times.append(epoch_time)

            train_loss = running_loss / len(train_loader)
            train_losses.append(train_loss)

            train_preds = torch.cat(all_train_preds)
            train_targets = torch.cat(all_train_targets)
            train_mae, train_mape, train_r2 = calculate_metrics(train_preds, train_targets)
            train_metrics['MAE'].append(train_mae)
            train_metrics['MAPE'].append(train_mape)
            train_metrics['R2'].append(train_r2)

            model.eval()
            val_loss = 0.0
            all_val_preds = []
            all_val_targets = []

            with torch.no_grad():
                for images, weights in val_loader:
                    images, weights = images.to(device), weights.to(device)

                    outputs = model(images)
                    loss = criterion(outputs.squeeze(), weights)

                    val_loss += loss.item()
                    all_val_preds.append(outputs.squeeze())
                    all_val_targets.append(weights)

            val_loss = val_loss / len(val_loader)
            val_losses.append(val_loss)

            val_preds = torch.cat(all_val_preds)
            val_targets = torch.cat(all_val_targets)
            val_mae, val_mape, val_r2 = calculate_metrics(val_preds, val_targets)
            val_metrics['MAE'].append(val_mae)
            val_metrics['MAPE'].append(val_mape)
            val_metrics['R2'].append(val_r2)

            scheduler.step()

            logging.info(f"\nEpoch {epoch+1}/{cfg.epochs}")
            logging.info(f"Train - Loss: {train_loss:.4f}, MAE: {train_mae:.4f}, MAPE: {train_mape:.2f}%, R2: {train_r2:.4f}")
            logging.info(f"Val - Loss: {val_loss:.4f}, MAE: {val_mae:.4f}, MAPE: {val_mape:.2f}%, R2: {val_r2:.4f}")
            logging.info(f"Epoch Training Time: {epoch_time:.2f} seconds")

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                # Save best model
                dense_save_model = model.module if isinstance(model, torch.nn.DataParallel) else model
                torch.save({'model_state_dict': dense_save_model.state_dict()}, dense_model_path)
                logging.info(f"Saved new best model with val_loss {val_loss:.4f} to {dense_model_path}")
            else:
                patience_counter += 1

            if patience_counter >= cfg.early_stopping_patience:
                logging.info(f"Early stopping triggered after {patience_counter} epochs without improvement")
                break

            plot_loss_curve(train_losses, val_losses, os.path.join(cfg.log_dir, 'loss_curve.png'))
            plot_metrics_curves(train_metrics, val_metrics, os.path.join(cfg.log_dir, 'metrics_curves.png'))
            plot_training_speed(epoch_times, os.path.join(cfg.log_dir, 'training_speed.png'))

    logging.info("\nEvaluating on test set...")
    model.eval()
    test_loss = 0.0
    all_test_preds = []
    all_test_targets = []

    with torch.no_grad():
        for images, weights in tqdm(test_loader, desc="Testing"):
            images, weights = images.to(device), weights.to(device)
            outputs = model(images)
            loss = criterion(outputs.squeeze(), weights)
            test_loss += loss.item()
            all_test_preds.append(outputs.squeeze())
            all_test_targets.append(weights)

    test_loss = test_loss / len(test_loader)
    test_preds = torch.cat(all_test_preds)
    test_targets = torch.cat(all_test_targets)
    test_mae, test_mape, test_r2 = calculate_metrics(test_preds, test_targets)

    # 打印测试集结果
    logging.info("\nTest Set Results:")
    logging.info(f"Loss: {test_loss:.4f}")
    logging.info(f"MAE: {test_mae:.4f}")
    logging.info(f"MAPE: {test_mape:.2f}%")
    logging.info(f"R2 Score: {test_r2:.4f}")

    if epoch_times:
        logging.info("\nTraining Summary:")
        logging.info(f"Total Parameters: {total_params:,}")
        logging.info(f"Trainable Parameters: {trainable_params:,}")
        logging.info(f"Average Training Time per Epoch: {np.mean(epoch_times):.2f} seconds")
        logging.info(f"Total Training Time: {np.sum(epoch_times):.2f} seconds")

    dense_save_model = model.module if isinstance(model, torch.nn.DataParallel) else model
    dense_model_state = dense_save_model.state_dict()
    os.makedirs(dense_dir, exist_ok=True)
    last_model_path = os.path.join(dense_dir, 'resnet18_dense_last.pth')
    torch.save({'model_state_dict': dense_model_state}, last_model_path)
    logging.info(f"Last epoch model saved at {last_model_path}")
