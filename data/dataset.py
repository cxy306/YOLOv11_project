import os
import torch
from torch.utils.data import Dataset
from PIL import Image

class YOLODataset(Dataset):
    def __init__(self, data_root, split='train', transforms=None, img_size=640):
        """
        Args:
            data_root: 数据集根目录（如 'E:/YOLOv11_project/data'）
            split: 'train' 或 'valid'
            transforms: 图像增强/预处理
            img_size: 输入图像尺寸
        """
        self.data_root = data_root
        self.split = split
        self.transforms = transforms
        self.img_size = img_size
        
        # 图片和标签文件夹路径
        self.img_dir = os.path.join(data_root, split, 'images')
        self.label_dir = os.path.join(data_root, split, 'labels')
        
        # 获取所有图片文件名（去掉后缀）
        self.img_files = [f for f in os.listdir(self.img_dir) 
                          if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        self.img_ids = [os.path.splitext(f)[0] for f in self.img_files]

    def __len__(self):
        return len(self.img_ids)

    def __getitem__(self, idx):
        img_id = self.img_ids[idx]
        img_ext = os.path.splitext(self.img_files[idx])[1]  # 保留原后缀
        
        # 1. 读取图像
        img_path = os.path.join(self.img_dir, f"{img_id}{img_ext}")
        img = Image.open(img_path).convert('RGB')
        img_w, img_h = img.size  # 原始宽高
        
        # 2. 读取标注文件
        label_path = os.path.join(self.label_dir, f"{img_id}.txt")
        targets = []
        if os.path.exists(label_path):
            with open(label_path, 'r') as f:
                lines = f.readlines()
                for line in lines:
                    line = line.strip()
                    if not line:
                        continue
                    # YOLO标注格式: class_id x_center y_center width height (归一化)
                    parts = list(map(float, line.split()))
                    if len(parts) != 5:
                        continue  # 跳过格式错误的行
                    
                    cls_id, x_c, y_c, w, h = parts
                    # 转换为 [x1, y1, x2, y2, cls] 格式（归一化坐标）
                    x1 = x_c - w / 2
                    y1 = y_c - h / 2
                    x2 = x_c + w / 2
                    y2 = y_c + h / 2
                    targets.append([x1, y1, x2, y2, cls_id])
        
        # 3. 应用图像增强
        if self.transforms:
            img = self.transforms(img)
        
        # 4. 转换为 tensor
        if len(targets) == 0:
            targets = torch.zeros((0, 5), dtype=torch.float32)
        else:
            targets = torch.tensor(targets, dtype=torch.float32)
        
        return img, targets