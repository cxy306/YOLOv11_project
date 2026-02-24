import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from configs.train_config import parse_opt
from data.dataset import YOLODataset
from data.transforms import get_val_transforms
from models.yolov11 import YOLOv11
from utils.metrics import calculate_map

@torch.no_grad()
def main():
    opt = parse_opt()
    val_dataset = YOLODataset(
        data_root=opt.data_path,
        split='val',
        transforms=get_val_transforms(opt.img_size)
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=opt.batch_size,
        shuffle=False,
        num_workers=opt.workers,
        collate_fn=lambda x: x
    )
    
    model = YOLOv11(num_classes=opt.num_classes).to(opt.device)
    model.load_state_dict(torch.load(os.path.join(opt.save_path, 'best.pt')))
    model.eval()
    
    all_preds = []
    all_targets = []
    for imgs, targets in tqdm(val_loader, desc='Validating'):
        imgs = imgs.to(opt.device)
        outputs = model(imgs)
        # 后处理得到预测框
        preds = postprocess(outputs)  # 需实现NMS等后处理
        all_preds.extend(preds)
        all_targets.extend(targets)
    
    map50, map = calculate_map(all_preds, all_targets)
    print(f'Validation mAP@0.5: {map50:.4f}, mAP@0.5:0.95: {map:.4f}')

if __name__ == '__main__':
    main()