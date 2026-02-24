import torch
import torchvision.transforms as T
import numpy as np
import random

class Mosaic:
    def __init__(self, img_size=640, p=0.5):
        self.img_size = img_size
        self.p = p

    def __call__(self, images, targets):
        if random.random() > self.p:
            return images[0], targets[0]  # 单张图返回
        
        # 简化版Mosaic实现
        mosaic_img = np.zeros((self.img_size*2, self.img_size*2, 3), dtype=np.uint8)
        mosaic_targets = []
        
        for i in range(4):
            h, w = images[i].shape[:2]
            # 计算位置
            x_off, y_off = (i%2)*self.img_size, (i//2)*self.img_size
            # 缩放图像
            scale = min(self.img_size/h, self.img_size/w)
            new_h, new_w = int(h*scale), int(w*scale)
            resized_img = T.Resize((new_h, new_w))(images[i])
            # 粘贴到mosaic
            x_pad = (self.img_size - new_w) // 2
            y_pad = (self.img_size - new_h) // 2
            mosaic_img[y_off+y_pad:y_off+y_pad+new_h,
                       x_off+x_pad:x_off+x_pad+new_w] = resized_img
            # 调整目标框
            for target in targets[i]:
                x1, y1, x2, y2, cls = target
                x1 = x1*scale + x_off + x_pad
                y1 = y1*scale + y_off + y_pad
                x2 = x2*scale + x_off + x_pad
                y2 = y2*scale + y_off + y_pad
                mosaic_targets.append([x1, y1, x2, y2, cls])
        
        # 缩放回目标尺寸
        mosaic_img = T.Resize((self.img_size, self.img_size))(torch.from_numpy(mosaic_img).permute(2,0,1))
        return mosaic_img, mosaic_targets

def get_train_transforms(img_size=640):
    return T.Compose([
        T.ToTensor(),
        T.RandomResizedCrop(img_size, scale=(0.8, 1.0)),
        T.RandomHorizontalFlip(p=0.5),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

def get_val_transforms(img_size=640):
    return T.Compose([
        T.ToTensor(),
        T.Resize((img_size, img_size)),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])