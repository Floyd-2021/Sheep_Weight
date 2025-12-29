import torch
from torch.utils.data import Dataset
import os
from PIL import Image
import numpy as np
import torch.nn.functional as F
import logging
import cv2

class CattleDepthDataset(Dataset):
    def __init__(self, path_list_file, transform=None, config=None, downsample_size=(224, 224)):  ###### 顶部：200，360。侧面：360，200
        self.image_paths = []
        self.depth_paths = []
        self.ir_paths = []
        # self.mask_paths = []
        self.weights = []
        self.transform = transform
        self.downsample_size = downsample_size
        self.crop_size_rate = (500 / 1920, 900 / 1080)              ###### 这是顶部的裁剪尺寸参数，下面那一行是侧面的
        # self.crop_size_rate = (1008 / 1920, 560 / 1080)  
        self.config = config

        with open(path_list_file, 'r') as file:
            for line in file:
                path_f = line.strip()
                for pos in ["top"]:                 ###### 顶部或侧面
                    rgb_path = os.path.join(path_f, f"{pos}_rgb.png")
                    depth_path = os.path.join(path_f, f"{pos}_ali_depth.png")
                    ir_path = os.path.join(path_f, f"{pos}_ali_ir.png")
                    # mask_path = os.path.join(path_f, f"{pos}_rgb_Sheep_mask_nohead.png")  ###### 只有背景分割或者背景分割+分割头腿   rgb_Sheep_mask_nohead
                    weight_path = os.path.join(path_f, "res.txt")
                    
                    if os.path.exists(rgb_path) and os.path.exists(depth_path) and os.path.exists(ir_path) and \
                       os.path.exists(weight_path):
                            # and os.path.exists(mask_path):  # 检查掩膜是否存在
                        self.image_paths.append(rgb_path)
                        self.depth_paths.append(depth_path)
                        self.ir_paths.append(ir_path)
                        # self.mask_paths.append(mask_path)  # 添加掩膜路径
                        with open(weight_path, 'r') as weight_file:
                            weight = float(weight_file.readline().strip())
                            self.weights.append(weight)

        if len(self.image_paths) == 0:
            raise ValueError("No valid image, depth, ir, mask and weight sets found.")
        logging.info(f"Loaded {len(self.image_paths)} image-depth-ir-mask-weight sets from {path_list_file}")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        # 加载RGB图像
        image = Image.open(self.image_paths[idx])
        if image.mode == 'RGBA':
            image = image.convert('RGB')
        elif image.mode != 'RGB':
            raise ValueError(f"Image at {self.image_paths[idx]} is not in RGB format.")

        # 加载深度图
        depth = Image.open(self.depth_paths[idx])
        if depth.mode != 'I;16':
            raise ValueError(f"Depth image at {self.depth_paths[idx]} is not in 16-bit format.")
        
        # 加载红外
        ir = Image.open(self.ir_paths[idx])
        if ir.mode != 'I;16':
            raise ValueError(f"ir image at {self.ir_paths[idx]} is not in 16-bit format.")

        # 加载掩膜
        # mask = Image.open(self.mask_paths[idx]).convert('L')
        
        # 调整掩膜到原图尺寸
        # mask = mask.resize(image.size, Image.NEAREST)
        
        # 验证图像尺寸是否足够裁剪
        width, height = image.size
        # 计算实际裁剪尺寸
        crop_width = int(width * self.crop_size_rate[0])
        crop_height = int(height * self.crop_size_rate[1])
        
        if crop_width <= 0 or crop_height <= 0:
            raise ValueError(f"Invalid crop size: width={crop_width}, height={crop_height} for image size {image.size}")
        
        # 计算裁剪区域(居中裁剪)
        left = int((width - crop_width) // 2)
        top = int((height - crop_height) // 2)
        right = left + crop_width
        bottom = top + crop_height
        
        # 裁剪
        image = image.crop((left, top, right, bottom))
        depth_array = np.array(depth, dtype=np.float32)
        depth_array = depth_array[top:bottom, left:right]
        ir_array = np.array(ir, dtype=np.float32)
        ir_array = ir_array[top:bottom, left:right]
        # mask = mask.crop((left, top, right, bottom))
        
        # 缩放                              ###### 可能需要统一缩放到224*224
        image = image.resize(self.downsample_size, Image.BILINEAR)
        # mask = mask.resize(self.downsample_size, Image.NEAREST)
        
        # 处理深度图（避免PIL转换，直接用opencv或numpy调整大小）
        depth_array = cv2.resize(depth_array, self.downsample_size, 
                            interpolation=cv2.INTER_NEAREST)
        
        # 处理红外图（避免PIL转换，直接用opencv或numpy调整大小）
        ir_array = cv2.resize(ir_array, self.downsample_size, 
                            interpolation=cv2.INTER_NEAREST)
        
        # 转换为tensor并归一化
        if self.transform:
            image = self.transform(image)
        else:
            image = torch.from_numpy(np.array(image)).float() / 255.0
            image = image.permute(2, 0, 1)
        
        # 处理深度图
        depth = torch.from_numpy(depth_array).float() / 65535.0
        depth = depth.unsqueeze(0)
        
        # 处理红外图
        ir = torch.from_numpy(ir_array).float() / 65535.0
        ir = ir.unsqueeze(0)

        # 处理掩膜
        # mask = torch.from_numpy(np.array(mask)).float() / 255.0
        # mask = mask.unsqueeze(0)
        
        # 应用掩膜                              ###### 如果没有背景分割就把这段屏蔽了就可以了
        # image = image * mask
        # depth = depth * mask
        # ir = ir * mask
        
        # 获取体重
        weight = torch.tensor(self.weights[idx], dtype=torch.float32)
        
        return image, weight         ###### 在这里控制使用几个模态, image, depth, ir,