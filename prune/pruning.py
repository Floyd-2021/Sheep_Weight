import logging
import os
import shutil
import sys
import copy
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
from torch.utils.data import DataLoader
from torchvision import transforms

REPO_ROOT = Path(__file__).resolve().parents[1]
TRAIN_DIR = REPO_ROOT / "train"
RD_PRUNE_DIR = Path(__file__).resolve().parent / "rd_prune"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(TRAIN_DIR) not in sys.path:
    sys.path.insert(0, str(TRAIN_DIR))
if str(RD_PRUNE_DIR) not in sys.path:
    sys.path.insert(0, str(RD_PRUNE_DIR))

from cattle_depth_dataset import CattleDepthDataset
from config import Config
from pruners import RDPruner, prune_weights_reparam
from resnet import resnet18

DENSE_MODEL_PATH = REPO_ROOT / "model" / "dense_model" / "resnet18_dense.pth"
PRUNED_MODEL_DIR = REPO_ROOT / "model" / "pruned_model"
LOG_DIR = Path(__file__).resolve().parent

# USE_SYNTH_DATA = True
# RD_CALIB_SIZE = 32
# RD_MAXSPS = 20
# RD_DATASET = "imagenet"

USE_SYNTH_DATA = False
RD_CALIB_SIZE = 256
RD_MAXSPS = 100
RD_DATASET = "cifar"
TARGETS = [
    (0.5, "resnet18_pruned_50.pth"),
]


def setup_logger(log_dir: Path) -> logging.Logger:
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("rd_pruning")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if not logger.handlers:
        formatter = logging.Formatter("%(asctime)s - %(message)s")
        fh = logging.FileHandler(str(log_dir / "pruning.log"))
        fh.setLevel(logging.INFO)
        fh.setFormatter(formatter)
        ch = logging.StreamHandler()
        ch.setLevel(logging.INFO)
        ch.setFormatter(formatter)
        logger.addHandler(fh)
        logger.addHandler(ch)
    return logger


def make_pruning_permanent(model: nn.Module, logger: logging.Logger) -> None:
    for name, module in model.named_modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)) and hasattr(module, "weight_mask"):
            try:
                prune.remove(module, "weight")
            except Exception as e:
                logger.warning(f"Could not remove pruning from {name}: {e}")


def perform_rd_pruning(
    dense_model: nn.Module,
    target_sparsity: float,
    val_loader: DataLoader,
    device: torch.device,
    cfg: Config,
    logger: logging.Logger,
) -> nn.Module:
    model_to_prune = copy.deepcopy(dense_model).to(device)
    prune_weights_reparam(model_to_prune)

    class RDArgs:
        pass

    rd_args = RDArgs()
    rd_args.model = "resnet18_sheep"
    rd_args.maxsps = RD_MAXSPS
    rd_args.dataset = RD_DATASET
    rd_args.synth_data = USE_SYNTH_DATA
    rd_args.calib_size = RD_CALIB_SIZE
    rd_args.weight_rewind = False
    rd_args.seed = 0
    rd_args.remask_per_iter = cfg.epochs
    rd_args.ranking = "l1"
    rd_args.prune_mode = "unstructured"
    rd_args.iter_start = 1
    rd_args.worst_case_curve = False
    rd_args.rd_cache_dir = str(LOG_DIR / "rd_cache")

    container = resnet18(num_classes=1).to(device)
    container.load_state_dict(dense_model.state_dict(), strict=False)

    rd_pruner = RDPruner()
    amounts, layers_str = rd_pruner(model_to_prune, target_sparsity, rd_args, val_loader, container, epoch_cnt=1)
    logger.info("Layerwise survival:")
    logger.info(layers_str)
    for i, a in enumerate(amounts):
        logger.info(f"layer-{i}: prune {float(a) * 100:.1f}%")

    make_pruning_permanent(model_to_prune, logger)
    return model_to_prune


def main() -> None:
    logger = setup_logger(LOG_DIR)

    if not DENSE_MODEL_PATH.exists():
        raise FileNotFoundError(f"Dense model not found: {DENSE_MODEL_PATH}")

    cfg = Config()
    if not os.path.isabs(cfg.val_data_path):
        cfg.val_data_path = str(REPO_ROOT / cfg.val_data_path)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if USE_SYNTH_DATA:
        val_loader = None
    else:
        data_transform = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )

        val_dataset = CattleDepthDataset(path_list_file=cfg.val_data_path, transform=data_transform, config=cfg)
        calib_size = min(256, len(val_dataset))
        if calib_size < len(val_dataset):
            g = torch.Generator()
            g.manual_seed(0)
            indices = torch.randperm(len(val_dataset), generator=g)[:calib_size].tolist()
            val_dataset_for_pruning = torch.utils.data.Subset(val_dataset, indices)
        else:
            val_dataset_for_pruning = val_dataset

        val_loader = DataLoader(
            val_dataset_for_pruning, batch_size=cfg.batch_size, shuffle=False, drop_last=False, num_workers=0
        )

    dense_model = resnet18(num_classes=1).to(device)
    dense_ckpt = torch.load(str(DENSE_MODEL_PATH), map_location=device)
    dense_state = dense_ckpt.get("model_state_dict", dense_ckpt)
    dense_model.load_state_dict(dense_state, strict=False)

    logger.info(f"Input Model: {DENSE_MODEL_PATH}")
    cache_root = LOG_DIR / "rd_cache"
    if cache_root.exists():
        shutil.rmtree(cache_root, ignore_errors=True)
    cache_root.mkdir(parents=True, exist_ok=True)

    PRUNED_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for sparsity, filename in TARGETS:
        output_path = PRUNED_MODEL_DIR / filename
        if output_path.exists():
            logger.info(f"Skip existing: {output_path}")
            continue
        logger.info(f"Output Path: {output_path}")
        logger.info(f"Target Sparsity: {sparsity}")
        pruned_model = perform_rd_pruning(dense_model, float(sparsity), val_loader, device, cfg, logger)
        torch.save({"model_state_dict": pruned_model.state_dict()}, str(output_path))
        logger.info(f"Saved pruned model to {output_path}")


if __name__ == "__main__":
    main()
