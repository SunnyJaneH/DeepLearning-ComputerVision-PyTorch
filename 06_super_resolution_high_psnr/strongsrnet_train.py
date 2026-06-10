# StrongSRNet - Super Resolution Network
# Dataset: Custom LR/HR image pairs
# Architecture: Head Conv + 24x FlashBlock (residual) + Tail Conv
# Loss: MSE | Optimizer: Adam + ReduceLROnPlateau | Deployed on NPU (MXQ)

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau
from PIL import Image
import numpy as np
from natsort import natsorted
from google.colab import drive

drive.mount('/content/drive')

device         = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
drive_save_path = '/content/drive/MyDrive/jieheng/255/lab2/models'
os.makedirs(drive_save_path, exist_ok=True)


class StandardCHWDataset(Dataset):
    def __init__(self, base_root, mode='train'):
        self.pairs = []
        self.mode  = mode.lower()

        def get_all_images(path):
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
            lr_imgs = get_all_images(lr_dir)
            hr_imgs = get_all_images(hr_dir)
            for lr, hr in zip(lr_imgs, hr_imgs):
                self.pairs.append((lr, hr))

    def __len__(self): return len(self.pairs)

    def __getitem__(self, idx):
        lr_path, hr_path = self.pairs[idx]
        lr = np.array(Image.open(lr_path).convert('RGB').resize((256, 256)), dtype=np.float32) / 255.0
        hr = np.array(Image.open(hr_path).convert('RGB').resize((256, 256)), dtype=np.float32) / 255.0
        return torch.from_numpy(lr.transpose(2, 0, 1)), torch.from_numpy(hr.transpose(2, 0, 1))


class FlashBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1)
        )
    def forward(self, x): return x + self.body(x)


class StrongSRNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.head       = nn.Conv2d(3, 64, 3, padding=1)
        self.body       = nn.Sequential(*[FlashBlock(64) for _ in range(24)])
        self.tail       = nn.Conv2d(64, 3, 3, padding=1)
        self.activation = nn.Sigmoid()

    def forward(self, x):
        x = self.head(x)
        x = self.body(x)
        x = self.tail(x)
        return self.activation(x)


LOCAL_ROOT = '/content/dataset_isolated'
dataset    = StandardCHWDataset(LOCAL_ROOT)
loader     = DataLoader(dataset, batch_size=16, shuffle=True, num_workers=2)

model     = StrongSRNet().to(device)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)
scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

for epoch in range(100):
    model.train()
    epoch_loss = 0.0
    for lr_batch, hr_batch in loader:
        lr_batch, hr_batch = lr_batch.to(device), hr_batch.to(device)
        optimizer.zero_grad()
        output = model(lr_batch)
        loss   = criterion(output, hr_batch)
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()
    avg_loss = epoch_loss / len(loader)
    scheduler.step(avg_loss)
    print(f"Epoch [{epoch+1}/100] Loss: {avg_loss:.6f}")

# Export to ONNX
ONNX_PATH = os.path.join(drive_save_path, 'JaneHeng_NPU_Final.onnx')
model = model.cpu().eval()
torch.onnx.export(model, torch.randn(1, 3, 256, 256), ONNX_PATH,
                  opset_version=11, input_names=['input'], output_names=['output'])
print(f"ONNX saved: {ONNX_PATH}")
