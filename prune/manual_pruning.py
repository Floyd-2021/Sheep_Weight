import argparse
import logging
import os
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.utils.prune as prune

REPO_ROOT = Path(__file__).resolve().parents[1]
TRAIN_DIR = REPO_ROOT / "train"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(TRAIN_DIR) not in sys.path:
    sys.path.insert(0, str(TRAIN_DIR))

from config import Config
from resnet import resnet18

DEFAULT_INPUT_MODEL_PATH = REPO_ROOT / "model" / "dense_model" / "resnet18_dense.pth"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "model" / "pruned_model"
DEFAULT_OUTPUT_NAME = "resnet18_pruned_manual.pth"
DEFAULT_LOG_PATH = REPO_ROOT / "logs" / "prune" / "manual_pruning.log"

LAYER_PRUNING_RATES_PERCENT = {
    0: 16.0,
    1: 25.0,
    2: 39.0,
    3: 39.0,
    4: 31.0,
    5: 8.0,
    6: 43.0,
    7: 43.0,
    8: 45.0,
    9: 38.0,
    10: 21.6,
    11: 52.0,
    12: 38.0,
    13: 49.0,
    14: 40.0,
    15: 16.0,
    16: 51.0,
    17: 42.0,
    18: 36.0,
    19: 35.0,
    20: 0.0,
}


def setup_logger(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("manual_pruning")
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


def resolve_existing_path(path_str: str) -> Path:
    p = Path(path_str)
    if p.is_absolute() and p.exists():
        return p
    candidates = [
        (REPO_ROOT / path_str),
        (Path.cwd() / path_str),
    ]
    for c in candidates:
        if c.exists():
            return c
    return p


def get_prunable_layers(model: nn.Module) -> list[tuple[str, nn.Module]]:
    prunable_layers: list[tuple[str, nn.Module]] = []
    for name, module in model.named_modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            prunable_layers.append((name, module))
    return prunable_layers


def compute_global_sparsity(model: nn.Module) -> float:
    total = 0
    nonzero = 0
    for p in model.parameters():
        total += p.numel()
        nonzero += torch.count_nonzero(p).item()
    if total == 0:
        return 0.0
    return 1.0 - (nonzero / total)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default=str(DEFAULT_INPUT_MODEL_PATH))
    parser.add_argument("--output_dir", type=str, default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--output_name", type=str, default=DEFAULT_OUTPUT_NAME)
    parser.add_argument("--log_path", type=str, default=str(DEFAULT_LOG_PATH))
    args = parser.parse_args()

    cfg = Config()
    _ = cfg

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log_path = Path(args.log_path)
    if not log_path.is_absolute():
        log_path = (REPO_ROOT / log_path).resolve()
    logger = setup_logger(log_path)

    model_path = resolve_existing_path(args.model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"Input model not found: {model_path}")

    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = (REPO_ROOT / output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / args.output_name

    logger.info(f"Input Model: {model_path}")
    logger.info(f"Output Model: {output_path}")

    model = resnet18(num_classes=1).to(device)
    ckpt = torch.load(str(model_path), map_location=device)
    state = ckpt.get("model_state_dict", ckpt)
    model.load_state_dict(state, strict=False)

    prunable_layers = get_prunable_layers(model)
    logger.info(f"Found {len(prunable_layers)} prunable layers.")

    if len(prunable_layers) != len(LAYER_PRUNING_RATES_PERCENT):
        logger.info(
            f"Configured rates: {len(LAYER_PRUNING_RATES_PERCENT)}, detected layers: {len(prunable_layers)}"
        )

    for idx, (name, module) in enumerate(prunable_layers):
        rate_percent = LAYER_PRUNING_RATES_PERCENT.get(idx)
        if rate_percent is None:
            logger.info(f"Layer-{idx} ({name}): No rate configured, skip")
            continue
        amount = float(rate_percent) / 100.0
        if amount <= 0:
            logger.info(f"Layer-{idx} ({name}): Skip")
            continue
        prune.l1_unstructured(module, name="weight", amount=amount)
        prune.remove(module, "weight")
        logger.info(f"Layer-{idx} ({name}): Pruned {rate_percent}%")

    torch.save({"model_state_dict": model.state_dict()}, str(output_path))
    logger.info(f"Saved pruned model to {output_path}")
    logger.info(f"Global Sparsity: {compute_global_sparsity(model) * 100:.2f}%")


if __name__ == "__main__":
    main()
