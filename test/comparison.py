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
from config import Config
from common import get_model_flops
from resnet import resnet18
from utils import get_model_sparsity

MODEL_A_PATH = "model/dense_model/resnet18_dense.pth"
MODEL_B_PATH = "model/dense_model/resnet18_dense_last.pth"
#MODEL_B_PATH = "model/pruned_model/resnet18_pruned_last_50.pth"
DATASET = "imagenet"
BATCH_SIZE = 48
NUM_WORKERS = 0
MAX_TEST_SAMPLES = 0
OUTPUT_DIR = "logs/test"


def setup_logger(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(f"comparison:{log_path}")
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
    for images, weights in tqdm(loader, desc="Evaluating", leave=False):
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


def main() -> None:
    cfg = Config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    test_list_path = Path(cfg.test_data_path)
    if not test_list_path.is_absolute():
        test_list_path = (REPO_ROOT / test_list_path).resolve()

    batch_size = int(BATCH_SIZE) if BATCH_SIZE else int(cfg.batch_size)
    data_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    test_dataset = CattleDepthDataset(path_list_file=str(test_list_path), transform=data_transform, config=cfg)

    if MAX_TEST_SAMPLES and MAX_TEST_SAMPLES > 0 and MAX_TEST_SAMPLES < len(test_dataset):
        g = torch.Generator()
        g.manual_seed(0)
        indices = torch.randperm(len(test_dataset), generator=g)[: int(MAX_TEST_SAMPLES)].tolist()
        test_dataset = torch.utils.data.Subset(test_dataset, indices)

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=int(NUM_WORKERS),
        drop_last=False,
        pin_memory=(device.type == "cuda"),
    )

    model_a_path = resolve_model_path(MODEL_A_PATH)
    model_b_path = resolve_model_path(MODEL_B_PATH)
    if not model_a_path.exists():
        raise FileNotFoundError(f"Model A not found: {model_a_path}")
    if not model_b_path.exists():
        raise FileNotFoundError(f"Model B not found: {model_b_path}")

    label_a = model_a_path.stem
    label_b = model_b_path.stem
    out_dir = Path(OUTPUT_DIR)
    if not out_dir.is_absolute():
        out_dir = (REPO_ROOT / out_dir).resolve()
    out_dir = (out_dir / f"{label_a}_vs_{label_b}").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    logger = setup_logger(out_dir / "comparison.log")
    logger.info(f"Model A: {model_a_path}")
    logger.info(f"Model B: {model_b_path}")
    logger.info(f"Output: {out_dir}")
    logger.info(f"Device: {device}")
    logger.info(f"Dataset list: {test_list_path}")
    logger.info(f"Batch size: {batch_size}")

    model_a = load_resnet18(model_a_path, device)
    model_b = load_resnet18(model_b_path, device)

    logger.info(f"Evaluating {label_a} ...")
    a_metrics = evaluate_model(model_a, test_loader, device)
    a_time = measure_inference_time(model_a, test_loader, device)
    a_total_params = count_parameters(model_a)
    a_sparsity = float(get_model_sparsity(model_a))
    a_flops_ratio = float(get_model_flops(model_a, dataset=DATASET))

    logger.info(f"Evaluating {label_b} ...")
    b_metrics = evaluate_model(model_b, test_loader, device)
    b_time = measure_inference_time(model_b, test_loader, device)
    b_total_params = count_parameters(model_b)
    b_sparsity = float(get_model_sparsity(model_b))
    b_flops_ratio = float(get_model_flops(model_b, dataset=DATASET))

    a_effective_params_m = (1.0 - a_sparsity) * a_total_params / 1e6
    b_effective_params_m = (1.0 - b_sparsity) * b_total_params / 1e6

    logger.info("-" * 80)
    logger.info(f"{'Metric':<20} | {label_a:<18} | {label_b:<18} | {'Delta (B-A)':<18}")
    logger.info("-" * 80)
    logger.info(f"{'MSE':<20} | {a_metrics['mse']:<18.6f} | {b_metrics['mse']:<18.6f} | {b_metrics['mse']-a_metrics['mse']:<+18.6f}")
    logger.info(f"{'MAE':<20} | {a_metrics['mae']:<18.6f} | {b_metrics['mae']:<18.6f} | {b_metrics['mae']-a_metrics['mae']:<+18.6f}")
    logger.info(f"{'MAPE (%)':<20} | {a_metrics['mape']:<18.3f} | {b_metrics['mape']:<18.3f} | {b_metrics['mape']-a_metrics['mape']:<+18.3f}")
    logger.info(f"{'R2':<20} | {a_metrics['r2']:<18.6f} | {b_metrics['r2']:<18.6f} | {b_metrics['r2']-a_metrics['r2']:<+18.6f}")
    logger.info("-" * 80)
    logger.info(f"{'Sparsity (%)':<20} | {a_sparsity*100:<18.2f} | {b_sparsity*100:<18.2f} | {(b_sparsity-a_sparsity)*100:<+18.2f}")
    logger.info(f"{'FLOPs (%)':<20} | {a_flops_ratio*100:<18.2f} | {b_flops_ratio*100:<18.2f} | {(b_flops_ratio-a_flops_ratio)*100:<+18.2f}")
    logger.info(f"{'Eff Params (M)':<20} | {a_effective_params_m:<18.3f} | {b_effective_params_m:<18.3f} | {b_effective_params_m-a_effective_params_m:<+18.3f}")
    logger.info("-" * 80)
    logger.info(f"{'Time/Img (ms)':<20} | {a_time['time_per_image_ms']:<18.3f} | {b_time['time_per_image_ms']:<18.3f} | {b_time['time_per_image_ms']-a_time['time_per_image_ms']:<+18.3f}")
    logger.info(f"{'Images/s':<20} | {a_time['images_per_second']:<18.2f} | {b_time['images_per_second']:<18.2f} | {b_time['images_per_second']-a_time['images_per_second']:<+18.2f}")
    logger.info("-" * 80)

    summary = {
        "model_a": str(model_a_path),
        "model_b": str(model_b_path),
        "label_a": label_a,
        "label_b": label_b,
        "dataset": DATASET,
        "batch_size": batch_size,
        "metrics": {"a": a_metrics, "b": b_metrics},
        "timing": {"a": a_time, "b": b_time},
        "params": {
            "a_total_params": a_total_params,
            "b_total_params": b_total_params,
            "a_sparsity": a_sparsity,
            "b_sparsity": b_sparsity,
            "a_flops_ratio": a_flops_ratio,
            "b_flops_ratio": b_flops_ratio,
        },
        "output_dir": str(out_dir),
    }
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    logger.info(f"Saved: {out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
