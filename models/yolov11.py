import torch
import torch.nn as nn
from ultralytics import YOLO  # 直接使用Ultralytics的YOLOv11实现

class YOLOv11(nn.Module):
    def __init__(self, num_classes=80, model_size='n'):
        super().__init__()
        # 加载预训练权重
        self.model = YOLO(f'yolov11{model_size}.pt').model
        # 替换最后一层以适应新类别数
        self.model.model[-1].cv3 = nn.Conv2d(256, 4 + 1 + num_classes, 1)

    def forward(self, x):
        return self.model(x)