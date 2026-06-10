# LeNet-5 Implementation
# Dataset: MNIST (10 classes, padded to 32x32)
# Architecture: LeNet-5 (Conv -> AvgPool -> Conv -> AvgPool -> FC x3)
# Optimizer: SGD + momentum | Final Test Acc: 98.65%

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
import pandas as pd
from google.colab import drive

drive.mount('/content/drive')

train_data = pd.read_csv('/content/drive/MyDrive/jieheng/255/mnist_train.csv')
test_data  = pd.read_csv('/content/drive/MyDrive/jieheng/255/mnist_test.csv')

X_train = torch.tensor(train_data.iloc[:, 1:].values, dtype=torch.float32) / 255.0
y_train = torch.tensor(train_data.iloc[:, 0].values, dtype=torch.long)
X_test  = torch.tensor(test_data.iloc[:, 1:].values, dtype=torch.float32) / 255.0
y_test  = torch.tensor(test_data.iloc[:, 0].values, dtype=torch.long)

# Reshape and pad to 32x32 for LeNet-5
X_train_padded = F.pad(X_train.view(-1, 1, 28, 28), (2, 2, 2, 2), "constant", 0)
X_test_padded  = F.pad(X_test.view(-1, 1, 28, 28), (2, 2, 2, 2), "constant", 0)

train_loader = DataLoader(TensorDataset(X_train_padded, y_train), batch_size=64, shuffle=True)
test_loader  = DataLoader(TensorDataset(X_test_padded, y_test), batch_size=64, shuffle=False)


class LeNet5(nn.Module):
    def __init__(self):
        super(LeNet5, self).__init__()
        self.conv1 = nn.Conv2d(1, 6, kernel_size=5, stride=1)
        self.pool1 = nn.AvgPool2d(kernel_size=2, stride=2)
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5, stride=1)
        self.pool2 = nn.AvgPool2d(kernel_size=2, stride=2)
        self.fc1   = nn.Linear(16 * 5 * 5, 120)
        self.fc2   = nn.Linear(120, 84)
        self.fc3   = nn.Linear(84, 10)

    def forward(self, x):
        x = torch.tanh(self.conv1(x)); x = self.pool1(x)
        x = torch.tanh(self.conv2(x)); x = self.pool2(x)
        x = x.view(-1, 16 * 5 * 5)
        x = torch.tanh(self.fc1(x))
        x = torch.tanh(self.fc2(x))
        return self.fc3(x)


model     = LeNet5()
criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(model.parameters(), lr=0.1, momentum=0.9)

def calculate_accuracy(loader):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for images, labels in loader:
            _, predicted = torch.max(model(images), 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return correct / total

for epoch in range(10):
    model.train()
    for images, labels in train_loader:
        optimizer.zero_grad()
        loss = criterion(model(images), labels)
        loss.backward()
        optimizer.step()
    train_acc = calculate_accuracy(train_loader)
    test_acc  = calculate_accuracy(test_loader)
    print(f"Epoch [{epoch+1}/10] | Train Acc: {train_acc:.4f} | Test Acc: {test_acc:.4f}")
