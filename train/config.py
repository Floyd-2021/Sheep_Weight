from dataclasses import dataclass
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

@dataclass
class Config:
    def __init__(self):
        # 数据集参数
        # self.percent = args.percent if args.percent else ""
        # self.distribution = args.distribution if args.distribution else ""
        # self.segment = args.segment if args.segment else ""
        # self.downsample_width_str = args.downsample_width_str if args.downsample_width_str  else ""
        
        # 训练超参数
        self.epochs = 60
        self.batch_size = 48
        self.learning_rate = 0.001
        self.early_stopping_patience = 12
        
        # 模型参数 - 从命令行参数获取
        # self.use_cross_attn = args.cross_attn if hasattr(args, 'cross_attn') else False
        # self.use_improved_fpn = args.improved_fpn if hasattr(args, 'improved_fpn') else False
        # self.use_graph = args.graph if hasattr(args, 'graph') else False
        # self.use_unified_fusion = args.unified_fusion if hasattr(args, 'unified_fusion') else False
        # self.no_conf = args.no_conf if hasattr(args, 'no_conf') else False
        # self.no_rgb =  args.no_rgb if hasattr(args, 'no_rgb') else False
        # self.no_depth =  args.no_depth if hasattr(args, 'no_depth') else False

        # 模型配置的保存路径
        # model_type = '_'.join(filter(None, [
        #     'attn' if self.use_cross_attn else '',
        #     'fpn' if self.use_improved_fpn else '',
        #     'graph' if self.use_graph else '',
        #     'unified_fusion' if self.use_unified_fusion else '',
        #     'no_conf' if self.no_conf else '',
        #     'no_rgb' if self.no_rgb else '',
        #     'no_depth' if self.no_depth else ''
        # ]))
        # self.model_name = f"model_{model_type}" if model_type != '' else ''

        # 模型配置的保存路径
        self.log_dir = str(REPO_ROOT / "logs" / "topfinal")
        #self.checkpoint_dir = f"{self.log_dir}/checkpoints"
        self.checkpoint_dir = str(REPO_ROOT / "model")

        # 添加梯度裁剪参数
        self.max_grad_norm = 1.0  # 梯度裁剪阈值

        # 数据集路径
        self._set_dataset_paths()
        
        # 创建必要目录
        self._create_directories()
    
    def _set_dataset_paths(self):
        base_name = f"large_cleaned_o1.txt"
        self.train_data_path = f"train_{base_name}"
        self.val_data_path = f"val_{base_name}"
        self.test_data_path = f"test_{base_name}"
    
    def _create_directories(self):
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        os.makedirs(self.log_dir, exist_ok=True)
