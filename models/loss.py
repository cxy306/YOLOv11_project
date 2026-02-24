import torch
import torch.nn as nn

class YOLOLoss(nn.Module):
    def __init__(self, num_classes=80):
        super().__init__()
        self.num_classes = num_classes
        self.bce = nn.BCEWithLogitsLoss()
        self.mse = nn.MSELoss()

    def forward(self, pred, targets):
        # 简化版损失函数，实际YOLOv11损失更复杂
        # pred: [B, 4 + 1 + num_classes, H, W]
        # targets: [B, N, 5] (x1,y1,x2,y2,cls)
        
        # 这里仅作示例，实际实现需参考官方YOLOv11代码
        obj_loss = self.bce(pred[:, 4, ...], torch.zeros_like(pred[:, 4, ...]))
        cls_loss = self.bce(pred[:, 5:, ...], torch.zeros_like(pred[:, 5:, ...]))
        box_loss = self.mse(pred[:, :4, ...], torch.zeros_like(pred[:, :4, ...]))
        
        return obj_loss + cls_loss + box_loss