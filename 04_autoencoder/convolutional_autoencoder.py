# Convolutional Autoencoder
# Dataset: Fashion-MNIST
# Architecture: Encoder (Conv x4 -> FC) + Decoder (FC -> ConvTranspose x3)
# Loss: MSE | Optimizer: Adam | Epochs: 50

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import pandas as pd
import matplotlib.pyplot as plt
import os
from google.colab import drive

drive.mount('/content/drive')

base_path  = '/content/drive/MyDrive/jieheng/255/assignment/'
train_path = os.path.join(base_path, 'fashion_mnist_train.csv')
test_path  = os.path.join(base_path, 'fashion_mnist_test.csv')

def load_data(path):
    df     = pd.read_csv(path)
    labels = torch.tensor(df.iloc[:, 0].values, dtype=torch.long)
    images = torch.tensor(df.iloc[:, 1:].values / 255.0, dtype=torch.float32).reshape(-1, 1, 28, 28)
    return TensorDataset(images, labels)

train_loader = DataLoader(load_data(train_path), batch_size=64, shuffle=True)
test_loader  = DataLoader(load_data(test_path),  batch_size=64, shuffle=False)


class Encoder(nn.Module):
    def __init__(self, in_channels, latent_dim=128):
        super(Encoder, self).__init__()
        self.conv_blocks = nn.Sequential(
            nn.Conv2d(in_channels, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128), nn.ReLU(),
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(256), nn.ReLU(),
            nn.Conv2d(256, 512, kernel_size=3, stride=2, padding=0),
            nn.BatchNorm2d(512), nn.ReLU(),
            nn.Conv2d(512, 1024, kernel_size=3, stride=1, padding=0),
            nn.BatchNorm2d(1024), nn.ReLU()
        )
        self.fc = nn.Linear(1024, latent_dim)

    def forward(self, x):
        x = self.conv_blocks(x)
        x = torch.flatten(x, 1)
        return self.fc(x)


class Decoder(nn.Module):
    def __init__(self, out_channels, latent_dim=128):
        super(Decoder, self).__init__()
        self.fc = nn.Linear(latent_dim, 1024)
        self.deconv_blocks = nn.Sequential(
            nn.ConvTranspose2d(1024, 512, kernel_size=7, stride=1, padding=0),
            nn.BatchNorm2d(512), nn.ReLU(),
            nn.ConvTranspose2d(512, 256, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(256), nn.ReLU(),
            nn.ConvTranspose2d(256, out_channels, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        x = self.fc(x)
        x = x.view(-1, 1024, 1, 1)
        return self.deconv_blocks(x)


class AutoEncoder(nn.Module):
    def __init__(self, in_channels, latent_dim=128):
        super(AutoEncoder, self).__init__()
        self.encoder = Encoder(in_channels, latent_dim)
        self.decoder = Decoder(in_channels, latent_dim)

    def encode(self, x): return self.encoder(x)
    def decode(self, x): return self.decoder(x)
    def forward(self, x): return self.decode(self.encode(x))


device    = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model     = AutoEncoder(in_channels=1, latent_dim=128).to(device)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)

for epoch in range(50):
    model.train()
    epoch_train_loss = 0.0
    for data, _ in train_loader:
        data = data.to(device)
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, data)
        loss.backward()
        optimizer.step()
        epoch_train_loss += loss.item()

    model.eval()
    epoch_test_loss = 0.0
    with torch.no_grad():
        for data, _ in test_loader:
            data = data.to(device)
            output = model(data)
            epoch_test_loss += criterion(output, data).item()

    print(f"Epoch [{epoch+1}/50] "
          f"Train Loss: {epoch_train_loss/len(train_loader):.4f} "
          f"Test Loss: {epoch_test_loss/len(test_loader):.4f}")
