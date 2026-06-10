# PlainSRNet (SwiftSRNet) - Lightweight Super Resolution
# Dataset: Custom LR/HR image pairs (L3 dataset)
# Architecture: Head Conv + N x PlainBlock (residual) + Tail Conv
# Loss: CombinedLoss (L1 + MSE) | Optimizer: Adam + CosineAnnealingLR
# Best Val PSNR: 23.95 dB | Deployed on NPU (MXQ)

import os
import random
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from PIL import Image
from torch.utils.data import Dataset
from torch.optim.lr_scheduler import CosineAnnealingLR
from natsort import natsorted
from google.colab import drive

drive.mount('/content/drive')

LOCAL_ROOT = '/content/dataset_lab3'
DRIVE_SAVE = '/content/drive/MyDrive/jieheng/255/lab3/models'
MODEL_NAME = 'JaneHeng_Lab3_E'
CKPT_PATH  = os.path.join(DRIVE_SAVE, f'{MODEL_NAME}.pth')
os.makedirs(DRIVE_SAVE, exist_ok=True)

DEVICE     = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
CHANNELS   = 64
NUM_BLOCKS = 16
BATCH_SIZE = 16
LR         = 1e-3
LR_MIN     = 1e-6
NUM_EPOCHS = 150


class PlainBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1),
        )
    def forward(self, x): return x + self.body(x)


class PlainSRNet(nn.Module):
    def __init__(self, channels=64, num_blocks=16):
        super().__init__()
        self.head       = nn.Conv2d(3, channels, 3, padding=1)
        self.body       = nn.Sequential(*[PlainBlock(channels) for _ in range(num_blocks)])
        self.tail       = nn.Conv2d(channels, 3, 3, padding=1)
        self.activation = nn.Sigmoid()

    def forward(self, x):
        x = self.head(x)
        x = self.body(x)
        return self.activation(self.tail(x))


class SRDataset(Dataset):
    def __init__(self, base_root, mode='train'):
        self.pairs = []
        self.mode  = mode

        def get_images(path):
            imgs = []
            if not os.path.exists(path): return []
            for root, _, files in os.walk(path):
                for f in files:
                    if f.lower().endswith(('.png', '.jpg', '.jpeg')):
                        imgs.append(os.path.join(root, f))
            return natsorted(imgs)

        suffixes = ['', '1', '2', '3', '4']
        for s in suffixes:
            lr_dir = os.path.join(base_root, f'LR_train{s}' if s else 'LR_train')
            hr_dir = os.path.join(base_root, f'HR_train{s}' if s else 'HR_train')
            for lr, hr in zip(get_images(lr_dir), get_images(hr_dir)):
                self.pairs.append((lr, hr))

    def __len__(self): return len(self.pairs)

    def __getitem__(self, idx):
        lr_path, hr_path = self.pairs[idx]
        lr = np.array(Image.open(lr_path).convert('RGB').resize((256, 256)), dtype=np.float32) / 255.0
        hr = np.array(Image.open(hr_path).convert('RGB').resize((256, 256)), dtype=np.float32) / 255.0
        return torch.from_numpy(lr.transpose(2, 0, 1)), torch.from_numpy(hr.transpose(2, 0, 1))


class CombinedLoss(nn.Module):
    def __init__(self, alpha=0.5):
        super().__init__()
        self.l1    = nn.L1Loss()
        self.mse   = nn.MSELoss()
        self.alpha = alpha

    def forward(self, pred, target):
        return self.alpha * self.l1(pred, target) + (1 - self.alpha) * self.mse(pred, target)


def calc_psnr(pred, gt):
    mse = torch.mean((pred - gt) ** 2).item()
    return 10 * torch.log10(torch.tensor(1.0 / mse)).item() if mse > 1e-10 else 100.0


dataset_train = SRDataset(LOCAL_ROOT, 'train')
dataset_val   = SRDataset(LOCAL_ROOT, 'val')

model     = PlainSRNet(CHANNELS, NUM_BLOCKS).to(DEVICE)
optimizer = optim.Adam(model.parameters(), lr=LR, betas=(0.9, 0.999))
criterion = CombinedLoss(alpha=0.5)
scheduler = CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS, eta_min=LR_MIN)

best_val_psnr = 0.0
indices = list(range(len(dataset_train)))

for epoch in range(1, NUM_EPOCHS + 1):
    model.train()
    epoch_loss = 0.0
    random.shuffle(indices)

    for i in range(0, len(indices), BATCH_SIZE):
        batch_idx = indices[i:i+BATCH_SIZE]
        lr_batch  = torch.stack([dataset_train[j][0] for j in batch_idx]).to(DEVICE)
        hr_batch  = torch.stack([dataset_train[j][1] for j in batch_idx]).to(DEVICE)
        optimizer.zero_grad()
        pred = model(lr_batch)
        loss = criterion(pred, hr_batch)
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()

    scheduler.step()

    # Validation PSNR
    model.eval()
    psnr_list = []
    with torch.no_grad():
        for j in range(len(dataset_val)):
            lr, hr = dataset_val[j]
            pred = model(lr.unsqueeze(0).to(DEVICE)).squeeze(0).cpu()
            psnr_list.append(calc_psnr(pred, hr))
    val_psnr = sum(psnr_list) / len(psnr_list)

    if val_psnr > best_val_psnr:
        best_val_psnr = val_psnr
        torch.save({'epoch': epoch, 'model_state_dict': model.state_dict(), 'best_psnr': best_val_psnr}, CKPT_PATH)

    print(f"Epoch [{epoch}/{NUM_EPOCHS}] Loss: {epoch_loss/len(indices)*BATCH_SIZE:.6f} | Val PSNR: {val_psnr:.2f} dB | Best: {best_val_psnr:.2f} dB")

# Export to ONNX
onnx_path = os.path.join(DRIVE_SAVE, f'{MODEL_NAME}.onnx')
model = PlainSRNet(CHANNELS, NUM_BLOCKS).cpu().eval()
ckpt  = torch.load(CKPT_PATH, map_location='cpu', weights_only=False)
model.load_state_dict(ckpt['model_state_dict'])
torch.onnx.export(model, torch.randn(1, 3, 256, 256), onnx_path,
                  opset_version=11, input_names=['input'], output_names=['output'])
print(f"ONNX saved: {onnx_path}")
