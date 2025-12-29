import json
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
TRAIN_DIR = REPO_ROOT / "train"
PRUNE_RD_DIR = REPO_ROOT / "prune" / "rd_prune"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(TRAIN_DIR) not in sys.path:
    sys.path.insert(0, str(TRAIN_DIR))
if str(PRUNE_RD_DIR) not in sys.path:
    sys.path.insert(0, str(PRUNE_RD_DIR))

from cattle_depth_dataset import CattleDepthDataset
from common import get_model_flops
from config import Config
from resnet import resnet18
from utils import get_model_sparsity

MODEL_PATH = "model/dense_model/resnet18_dense.pth"
#MODEL_PATH = "model/pruned_model/resnet18_pruned_30.pth"
DATASET = "imagenet"
BATCH_SIZE = 48
NUM_WORKERS = 0
MAX_TEST_SAMPLES = 0
LOG_PATH = "logs/test/test_model.log"


def setup_logger(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("test_model")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if not logger.handlers:
        formatter = logging.Formatter("%(asctime)s - %(message)s")
        fh = logging.FileHandler(str(log_path), encoding="utf-8")
        fh.setLevel(logging.INFO)
        fh.setFormatter(formatter)
        ch = logging.StreamHandler()
        ch.setLevel(logging.INFO)
        ch.setFormatter(formatter)
        logger.addHandler(fh)
        logger.addHandler(ch)
    return logger


def resolve_model_path(raw: str) -> Path:
    p = Path(raw)
    if p.is_absolute() and p.exists():
        return p
    candidates = [
        (REPO_ROOT / raw),
        (Path.cwd() / raw),
        (REPO_ROOT / "model" / "dense_model" / raw),
        (REPO_ROOT / "model" / "pruned_model" / raw),
    ]
    for c in candidates:
        if c.exists():
            return c
    return p


def calculate_metrics(pred: torch.Tensor, true: torch.Tensor) -> dict:
    pred_np = pred.detach().cpu().numpy()
    true_np = true.detach().cpu().numpy()
    mae = float(np.mean(np.abs(pred_np - true_np)))
    epsilon = 1e-7
    mape = float(np.mean(np.abs((pred_np - true_np) / (true_np + epsilon))) * 100)
    ss_tot = float(np.sum((true_np - true_np.mean()) ** 2))
    ss_res = float(np.sum((true_np - pred_np) ** 2))
    r2 = float(1 - (ss_res / ss_tot)) if ss_tot > 0 else float("nan")
    return {"mae": mae, "mape": mape, "r2": r2}


@torch.no_grad()
def evaluate_model(model: nn.Module, loader: DataLoader, device: torch.device) -> dict:
    criterion = nn.MSELoss()
    model.eval()
    total_loss = 0.0
    preds = []
    targets = []
    for images, weights in tqdm(loader, desc="Testing", leave=False):
        images = images.to(device, non_blocking=True)
        weights = weights.to(device, non_blocking=True)
        outputs = model(images).view(-1)
        loss = criterion(outputs, weights.view(-1))
        total_loss += float(loss.item())
        preds.append(outputs)
        targets.append(weights.view(-1))
    preds_t = torch.cat(preds, dim=0)
    targets_t = torch.cat(targets, dim=0)
    metrics = calculate_metrics(preds_t, targets_t)
    metrics["mse"] = total_loss / max(1, len(loader))
    metrics["num_samples"] = int(preds_t.numel())
    return metrics


@torch.no_grad()
def measure_inference_time(model: nn.Module, loader: DataLoader, device: torch.device, warmup_batches: int = 5) -> dict:
    model.eval()
    use_cuda = torch.cuda.is_available() and device.type == "cuda"
    total_time = 0.0
    total_images = 0
    warmup = min(int(warmup_batches), max(0, len(loader) - 1))

    for i, (images, _) in enumerate(loader):
        images = images.to(device, non_blocking=True)
        if use_cuda:
            torch.cuda.synchronize()
        start = time.time()
        _ = model(images)
        if use_cuda:
            torch.cuda.synchronize()
        end = time.time()
        if i >= warmup:
            total_time += (end - start)
            total_images += int(images.size(0))

    if total_images == 0:
        for images, _ in loader:
            total_images += int(images.size(0))

    avg_time_per_image = total_time / max(1, total_images)
    images_per_second = total_images / max(1e-8, total_time)
    avg_time_per_batch = total_time / max(1, len(loader) - warmup)
    return {
        "time_per_image_ms": avg_time_per_image * 1000.0,
        "images_per_second": images_per_second,
        "time_per_batch_ms": avg_time_per_batch * 1000.0,
        "measured_images": total_images,
    }


def count_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def load_resnet18(model_path: Path, device: torch.device) -> nn.Module:
    model = resnet18(num_classes=1).to(device)
    ckpt = torch.load(str(model_path), map_location=device)
    state = ckpt.get("model_state_dict", ckpt)
    model.load_state_dict(state, strict=False)
    return model


def main() -> None:
    cfg = Config()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    test_list_path = Path(cfg.test_data_path)
    if not test_list_path.is_absolute():
        test_list_path = (REPO_ROOT / test_list_path).resolve()
    if not test_list_path.exists():
        raise FileNotFoundError(f"Test list not found: {test_list_path}")

    log_path = Path(LOG_PATH)
    if not log_path.is_absolute():
        log_path = (REPO_ROOT / log_path).resolve()
    logger = setup_logger(log_path)

    env_max_samples = os.getenv("TEST_MODEL_MAX_SAMPLES")
    max_samples = int(env_max_samples) if env_max_samples else int(MAX_TEST_SAMPLES)

    batch_size = int(BATCH_SIZE) if BATCH_SIZE else int(cfg.batch_size)

    logger.info("-" * 80)
    logger.info(f"Model: {MODEL_PATH}")
    logger.info(f"Device: {device}")
    logger.info(f"Test list: {test_list_path}")
    logger.info(f"Batch size: {batch_size}")
    logger.info(f"Num workers: {NUM_WORKERS}")
    logger.info(f"Dataset: {DATASET}")
    logger.info(f"Max test samples: {max_samples}")

    data_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    test_dataset = CattleDepthDataset(path_list_file=str(test_list_path), transform=data_transform, config=cfg)

    if max_samples and max_samples > 0 and max_samples < len(test_dataset):
        g = torch.Generator()
        g.manual_seed(0)
        indices = torch.randperm(len(test_dataset), generator=g)[:max_samples].tolist()
        test_dataset = torch.utils.data.Subset(test_dataset, indices)

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=int(NUM_WORKERS),
        drop_last=False,
        pin_memory=(device.type == "cuda"),
    )

    model_path = resolve_model_path(MODEL_PATH)
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    model = load_resnet18(model_path, device)
    metrics = evaluate_model(model, test_loader, device)
    timing = measure_inference_time(model, test_loader, device)
    sparsity = float(get_model_sparsity(model))
    flops_ratio = float(get_model_flops(model, dataset=DATASET))
    total_params = count_parameters(model)
    effective_params_m = (1.0 - sparsity) * total_params / 1e6

    logger.info(f"MSE: {metrics['mse']:.6f}")
    logger.info(f"MAE: {metrics['mae']:.6f}")
    logger.info(f"MAPE(%): {metrics['mape']:.3f}")
    logger.info(f"R2: {metrics['r2']:.6f}")
    logger.info(f"Sparsity(%): {sparsity*100:.2f}")
    logger.info(f"FLOPs(%): {flops_ratio*100:.2f}")
    logger.info(f"Eff Params(M): {effective_params_m:.3f}")
    logger.info(f"Time/Img(ms): {timing['time_per_image_ms']:.3f}")
    logger.info(f"Images/s: {timing['images_per_second']:.2f}")

    summary = {
        "model_path": str(model_path),
        "dataset": DATASET,
        "batch_size": batch_size,
        "num_workers": int(NUM_WORKERS),
        "max_test_samples": max_samples,
        "metrics": metrics,
        "timing": timing,
        "params": {
            "total_params": total_params,
            "sparsity": sparsity,
            "flops_ratio": flops_ratio,
            "effective_params_m": effective_params_m,
        },
    }
    logger.info(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
