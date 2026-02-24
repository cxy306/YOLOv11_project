import argparse

def parse_opt():
    parser = argparse.ArgumentParser()
    # 基础设置
    parser.add_argument('--data_path', type=str, default='E:/YOLOv11_project/data', help='数据集路径')
    parser.add_argument('--epochs', type=int, default=100, help='训练轮数')
    parser.add_argument('--batch_size', type=int, default=16, help='批次大小')
    parser.add_argument('--img_size', type=int, default=640, help='输入图像尺寸')
    parser.add_argument('--num_classes', type=int, default=4, help='类别数量')
    
    # 优化器设置
    parser.add_argument('--lr', type=float, default=1e-3, help='学习率')
    parser.add_argument('--weight_decay', type=float, default=5e-4, help='权重衰减')
    parser.add_argument('--momentum', type=float, default=0.9, help='SGD动量')
    
    # 其他
    parser.add_argument('--workers', type=int, default=4, help='数据加载线程数')
    parser.add_argument('--device', type=str, default='cuda', help='训练设备')
    parser.add_argument('--save_path', type=str, default='./runs/train', help='结果保存路径')
    parser.add_argument('--resume', type=str, default=None, help='恢复训练的权重路径')
    
    opt = parser.parse_args()
    return opt