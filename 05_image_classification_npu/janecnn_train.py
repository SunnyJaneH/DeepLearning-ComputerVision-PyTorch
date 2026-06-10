# JaneCNN - Custom CNN for Image Classification
# Dataset: ImageNet-20 (20-class subset)
# Architecture: 5-block custom CNN with BatchNorm + LeakyReLU + AdaptiveAvgPool
# Optimizer: Adam + StepLR | Best Val Acc: 68.30% | Exported to ONNX + MXQ (NPU)

import os
import zipfile
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, transforms
from PIL import Image
import matplotlib.pyplot as plt
from google.colab import drive

drive.mount('/content/drive')

torch.manual_seed(22)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DRIVE_BASE = "/content/drive/MyDrive/jieheng/255/lab1"
TRAIN_ZIP  = f"{DRIVE_BASE}/imagenet_train20.zip"
VAL_ZIP    = f"{DRIVE_BASE}/imagenet_val20.zip"
VAL_TXT    = f"{DRIVE_BASE}/imagenet_val20.txt"
SAVE_PATH  = f"{DRIVE_BASE}/best_model_lab1.pth"
ONNX_PATH  = f"{DRIVE_BASE}/janecnn_lab1.onnx"

EXTRACT_DIR = "/content/data"
TRAIN_DIR   = f"{EXTRACT_DIR}/imagenet_train20a"
VAL_DIR     = f"{EXTRACT_DIR}/imagenet_val20"
IMAGE_SIZE  = 240
BATCH_SIZE  = 64
EPOCHS      = 30
NUM_CLASSES = 20

os.makedirs(EXTRACT_DIR, exist_ok=True)
for zip_path, folder in [(TRAIN_ZIP, TRAIN_DIR), (VAL_ZIP, VAL_DIR)]:
    if not os.path.exists(folder):
        with zipfile.ZipFile(zip_path, 'r') as zf:
            zf.extractall(EXTRACT_DIR)


class ValDataset(Dataset):
    def __init__(self, val_dir, txt_file, transform=None):
        self.val_dir = val_dir
        self.transform = transform
        self.samples = []
        with open(txt_file, 'r') as f:
            for line in f.readlines():
                parts = line.strip().split()
                self.samples.append((parts[0], int(parts[1])))

    def __len__(self): return len(self.samples)
    def __getitem__(self, idx):
        filename, label = self.samples[idx]
        img = Image.open(os.path.join(self.val_dir, filename)).convert("RGB")
        if self.transform: img = self.transform(img)
        return img, label


train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=15),
    transforms.ColorJitter(brightness=0.3, contrast=0.4, saturation=0.2),
    transforms.RandomResizedCrop(size=IMAGE_SIZE, scale=(0.8, 1.0)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])
val_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

train_loader = DataLoader(datasets.ImageFolder(TRAIN_DIR, train_transform), batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True)
val_loader   = DataLoader(ValDataset(VAL_DIR, VAL_TXT, val_transform), batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)


class JaneCNN(nn.Module):
    def __init__(self, num_classes=20):
        super(JaneCNN, self).__init__()
        self.block1 = nn.Sequential(nn.Conv2d(3, 32, 5, padding=2, bias=False), nn.BatchNorm2d(32), nn.LeakyReLU(0.1, True), nn.MaxPool2d(2, 2))
        self.block2 = nn.Sequential(nn.Conv2d(32, 48, 3, padding=1, bias=False), nn.BatchNorm2d(48), nn.LeakyReLU(0.1, True), nn.MaxPool2d(2, 2))
        self.block3 = nn.Sequential(
            nn.Conv2d(48, 96, 3, padding=1, bias=False), nn.BatchNorm2d(96), nn.LeakyReLU(0.1, True),
            nn.Conv2d(96, 96, 3, padding=1, bias=False), nn.BatchNorm2d(96), nn.LeakyReLU(0.1, True),
            nn.MaxPool2d(2, 2)
        )
        self.block4 = nn.Sequential(nn.Conv2d(96, 192, 3, padding=1, bias=False), nn.BatchNorm2d(192), nn.LeakyReLU(0.1, True), nn.MaxPool2d(2, 2))
        self.block5 = nn.Sequential(nn.Conv2d(192, 192, 3, padding=1, bias=False), nn.BatchNorm2d(192), nn.LeakyReLU(0.1, True), nn.AdaptiveAvgPool2d((4, 4)))
        self.classifier = nn.Sequential(nn.Flatten(), nn.Linear(192 * 4 * 4, 384), nn.LeakyReLU(0.1, True), nn.Dropout(p=0.4), nn.Linear(384, num_classes))
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d): nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='leaky_relu')
            elif isinstance(m, nn.BatchNorm2d): nn.init.constant_(m.weight, 1); nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear): nn.init.xavier_normal_(m.weight); nn.init.constant_(m.bias, 0)

    def forward(self, x):
        for block in [self.block1, self.block2, self.block3, self.block4, self.block5]:
            x = block(x)
        return self.classifier(x)


model     = JaneCNN(NUM_CLASSES).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

best_val_acc = 0.0
for epoch in range(1, EPOCHS + 1):
    model.train()
    running_loss = correct_train = total_train = 0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward(); optimizer.step()
        running_loss += loss.item() * images.size(0)
        correct_train += (outputs.argmax(1) == labels).sum().item()
        total_train += labels.size(0)

    model.eval()
    correct_val = total_val = 0
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            correct_val += (model(images).argmax(1) == labels).sum().item()
            total_val += labels.size(0)

    val_acc = correct_val / total_val
    scheduler.step()
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), SAVE_PATH)
    print(f"Epoch [{epoch:3d}/{EPOCHS}] Loss: {running_loss/total_train:.4f} | Train: {correct_train/total_train*100:.2f}% | Val: {val_acc*100:.2f}%")

print(f"\nBest Val Acc: {best_val_acc*100:.2f}%")

# Export to ONNX
model.load_state_dict(torch.load(SAVE_PATH, map_location='cpu'))
model = model.cpu().eval()
torch.onnx.export(model, torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE), ONNX_PATH,
                  export_params=True, opset_version=18, input_names=["input"], output_names=["output"])
print(f"ONNX saved: {ONNX_PATH}")
