import os
import torch
import time
from torch.utils.data import DataLoader
from torch.optim import SGD
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

from configs.train_config import parse_opt
from data.dataset import YOLODataset  # 导入适配后的数据集类
from data.transforms import get_train_transforms, get_val_transforms, Mosaic
from models.yolov11 import YOLOv11
from models.loss import YOLOLoss
from utils.logger import Logger

# 自定义collate_fn，处理可变长度的目标框
def collate_fn(batch):
    imgs, targets = zip(*batch)
    imgs = torch.stack(imgs, 0)  # 堆叠图像为 [B, C, H, W]
    # targets 保持为列表格式，每个元素是单张图的目标 tensor [N, 5]
    return imgs, list(targets)

def train_one_epoch(model, loader, criterion, optimizer, device, epoch):
    model.train()
    total_loss = 0.0
    pbar = tqdm(loader, desc=f'Epoch {epoch} [Train]')
    for imgs, targets in pbar:
        imgs = imgs.to(device)
        # 将targets列表中的每个tensor移到设备上
        targets = [t.to(device) for t in targets]
        
        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        pbar.set_postfix(loss=loss.item())
    
    return total_loss / len(loader)

@torch.no_grad()
def validate(model, loader, criterion, device, epoch):
    model.eval()
    total_loss = 0.0
    pbar = tqdm(loader, desc=f'Epoch {epoch} [Val]')
    for imgs, targets in pbar:
        imgs = imgs.to(device)
        targets = [t.to(device) for t in targets]
        
        outputs = model(imgs)
        loss = criterion(outputs, targets)
        total_loss += loss.item()
        pbar.set_postfix(loss=loss.item())
    
    return total_loss / len(loader)

def main():
    # 1. 解析配置参数
    opt = parse_opt()
    # 创建保存目录
    os.makedirs(opt.save_path, exist_ok=True)
    logger = Logger(os.path.join(opt.save_path, 'train.log'))
    
    # 2. 校验数据集路径（关键！避免路径错误）
    logger.info(f'开始校验数据集路径: {opt.data_path}')
    # 检查训练集路径
    train_img_dir = os.path.join(opt.data_path, 'train', 'images')
    train_label_dir = os.path.join(opt.data_path, 'train', 'labels')
    # 检查验证集路径
    val_img_dir = os.path.join(opt.data_path, 'valid', 'images')
    val_label_dir = os.path.join(opt.data_path, 'valid', 'labels')
    
    # 校验路径是否存在
    path_check_list = [
        (train_img_dir, '训练集图片文件夹'),
        (train_label_dir, '训练集标注文件夹'),
        (val_img_dir, '验证集图片文件夹'),
        (val_label_dir, '验证集标注文件夹')
    ]
    
    for path, desc in path_check_list:
        if not os.path.exists(path):
            logger.error(f'❌ {desc}不存在: {path}')
            raise FileNotFoundError(f'请检查数据集路径！{desc}不存在: {path}')
        else:
            logger.info(f'✅ {desc}存在: {path}')
    
    # 3. 初始化数据集（完全适配你的文件结构）
    logger.info('开始初始化数据集...')
    train_dataset = YOLODataset(
        data_root=opt.data_path,       # 数据集根目录（E:/YOLOv11_project/data）
        split='train',                 # 训练集
        transforms=get_train_transforms(opt.img_size),  # 训练集增强
        img_size=opt.img_size
    )
    
    val_dataset = YOLODataset(
        data_root=opt.data_path,       # 数据集根目录
        split='valid',                 # 验证集（注意是valid不是val）
        transforms=get_val_transforms(opt.img_size),    # 验证集仅预处理
        img_size=opt.img_size
    )
    
    # 打印数据集信息，方便排查
    logger.info(f'训练集样本数: {len(train_dataset)}')
    logger.info(f'验证集样本数: {len(val_dataset)}')
    
    # 4. 初始化DataLoader（使用自定义collate_fn）
    train_loader = DataLoader(
        train_dataset,
        batch_size=opt.batch_size,
        shuffle=True,
        num_workers=opt.workers,
        collate_fn=collate_fn,  # 处理可变长度目标
        pin_memory=True,        # 加速GPU加载
        drop_last=True          # 丢弃最后一个不完整批次
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=opt.batch_size,
        shuffle=False,
        num_workers=opt.workers,
        collate_fn=collate_fn,
        pin_memory=True
    )
    
    # 5. 模型、损失、优化器初始化
    logger.info('初始化模型和优化器...')
    model = YOLOv11(num_classes=opt.num_classes).to(opt.device)
    criterion = YOLOLoss(num_classes=opt.num_classes).to(opt.device)
    optimizer = SGD(model.parameters(), lr=opt.lr, momentum=opt.momentum, weight_decay=opt.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=opt.epochs)
    
    # 6. 恢复训练（如果需要）
    if opt.resume:
        if os.path.exists(opt.resume):
            model.load_state_dict(torch.load(opt.resume, map_location=opt.device))
            logger.info(f'✅ 从 {opt.resume} 恢复训练')
        else:
            logger.warning(f'⚠️ 恢复训练的权重文件不存在: {opt.resume}，将从头训练')
    
    # 7. 训练循环
    logger.info('开始训练...')
    best_val_loss = float('inf')
    start_time = time.time()
    
    for epoch in range(opt.epochs):
        # 训练一轮
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, opt.device, epoch)
        # 验证一轮
        val_loss = validate(model, val_loader, criterion, opt.device, epoch)
        # 更新学习率
        scheduler.step()
        
        # 日志记录
        logger.info(f'Epoch {epoch:3d} | 训练损失: {train_loss:.4f} | 验证损失: {val_loss:.4f} | 学习率: {scheduler.get_last_lr()[0]:.6f}')
        
        # 保存最佳模型
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_path = os.path.join(opt.save_path, 'best.pt')
            torch.save(model.state_dict(), best_model_path)
            logger.info(f'📌 保存最佳模型到: {best_model_path}')
        
        # 每10轮保存一次检查点
        if epoch % 10 == 0:
            checkpoint_path = os.path.join(opt.save_path, f'epoch_{epoch}.pt')
            torch.save(model.state_dict(), checkpoint_path)
            logger.info(f'💾 保存检查点到: {checkpoint_path}')
    
    # 训练结束
    total_time = time.time() - start_time
    logger.info(f'🎉 训练完成！总耗时: {total_time/3600:.2f} 小时')
    # 保存最后一轮模型
    last_model_path = os.path.join(opt.save_path, 'last.pt')
    torch.save(model.state_dict(), last_model_path)
    logger.info(f'💾 保存最后一轮模型到: {last_model_path}')

if __name__ == '__main__':
    main()