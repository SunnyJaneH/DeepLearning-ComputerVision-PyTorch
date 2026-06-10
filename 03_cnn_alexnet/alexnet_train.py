# AlexNet Implementation and Feature Visualization
# Dataset: ImageNet-20 (20-class subset)
# Architecture: AlexNet (5 Conv + 3 FC)
# Optimizer: SGD + CosineAnnealingLR | Target Val Acc: 55% | Achieved: 56.80% (epoch 40)

import os
import zipfile
import glob
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np
from google.colab import drive

drive.mount('/content/drive')

DRIVE_BASE = "/content/drive/MyDrive/jieheng/255/lab1"
TRAIN_ZIP  = f"{DRIVE_BASE}/imagenet_train20.zip"
VAL_ZIP    = f"{DRIVE_BASE}/imagenet_val20.zip"
TRAIN_TXT  = f"{DRIVE_BASE}/imagenet_train20.txt"
VAL_TXT    = f"{DRIVE_BASE}/imagenet_val20.txt"
CHECKPOINT = f"{DRIVE_BASE}/alexnet_professional_checkpoint.pth"

os.makedirs('/content/imagenet20', exist_ok=True)
for zip_path, folder in [(TRAIN_ZIP, 'train'), (VAL_ZIP, 'val')]:
    if os.path.exists(zip_path) and not os.path.exists(f'/content/imagenet20/{folder}'):
        with zipfile.ZipFile(zip_path, 'r') as z:
            z.extractall(f'/content/imagenet20/{folder}')

train_transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.RandomCrop((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(5),
    transforms.ColorJitter(brightness=0.1, contrast=0.1),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])
val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])


class ImageNetSubset(Dataset):
    def __init__(self, txt_file, img_dir, transform=None):
        self.transform = transform
        self.img_labels = []
        all_paths = glob.glob(os.path.join(img_dir, '**', '*.JPEG'), recursive=True)
        path_map  = {os.path.basename(p): p for p in all_paths}
        with open(txt_file, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) == 2 and parts[0] in path_map:
                    self.img_labels.append((path_map[parts[0]], int(parts[1])))

    def __len__(self): return len(self.img_labels)
    def __getitem__(self, idx):
        path, label = self.img_labels[idx]
        img = Image.open(path).convert('RGB')
        if self.transform: img = self.transform(img)
        return img, label


train_loader = DataLoader(ImageNetSubset(TRAIN_TXT, '/content/imagenet20/train', train_transform), batch_size=64, shuffle=True)
val_loader   = DataLoader(ImageNetSubset(VAL_TXT, '/content/imagenet20/val', val_transform), batch_size=64)


class MyAlexNet(nn.Module):
    def __init__(self, num_classes=20):
        super(MyAlexNet, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 96, kernel_size=11, stride=4, padding=5), nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.Conv2d(96, 256, kernel_size=5, padding=2), nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.Conv2d(256, 384, kernel_size=3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(384, 384, kernel_size=3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(384, 256, kernel_size=3, padding=1), nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.3), nn.Linear(256 * 6 * 6, 4096), nn.ReLU(inplace=True),
            nn.Dropout(p=0.3), nn.Linear(4096, 4096), nn.ReLU(inplace=True),
            nn.Linear(4096, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)


device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model     = MyAlexNet(num_classes=20).to(device)
optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9, weight_decay=0.0005)
criterion = nn.CrossEntropyLoss()
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=100)

def get_accuracy(loader, model):
    correct = total = 0
    model.eval()
    with torch.no_grad():
        for imgs, lbls in loader:
            imgs, lbls = imgs.to(device), lbls.to(device)
            _, pred = torch.max(model(imgs), 1)
            total += lbls.size(0)
            correct += (pred == lbls).sum().item()
    return 100 * correct / total

for epoch in range(100):
    model.train()
    running_loss = 0.0
    for imgs, lbls in train_loader:
        imgs, lbls = imgs.to(device), lbls.to(device)
        optimizer.zero_grad()
        loss = criterion(model(imgs), lbls)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        running_loss += loss.item()
    scheduler.step()
    t_acc = get_accuracy(train_loader, model)
    v_acc = get_accuracy(val_loader, model)
    print(f"Epoch [{epoch+1}/100] Loss: {running_loss/len(train_loader):.4f} | Train: {t_acc:.2f}% | Val: {v_acc:.2f}%")
    torch.save({'model_state_dict': model.state_dict()}, CHECKPOINT)
    if v_acc >= 55.0 and t_acc >= 55.0:
        print(f"Target 55% reached at epoch {epoch+1}!")
        break
