# Binary Neural Network from Scratch
# Dataset: MNIST (binary subset)
# Architecture: 784 -> 100 (ReLU) -> 1 (Sigmoid)
# Loss: Binary Cross-Entropy

import torch
import pandas as pd
import matplotlib.pyplot as plt
from google.colab import drive

drive.mount('/content/drive')

data = pd.read_csv('/content/drive/MyDrive/jieheng/255/mnist_train_binary.csv')

# Sigmoid activation function
def sigmoid(z):
    return 1.0 / (1.0 + torch.exp(-z))

# ReLU activation function
def relu(z):
    return torch.clamp(z, min=0)

torch.manual_seed(0)
n_input, n_hidden, n_output = 784, 100, 1

# He initialization for ReLU (hidden layer)
std1 = 2.0 / (n_input + n_hidden) ** 0.5
W1 = torch.randn(n_hidden, n_input) * std1

# Xavier initialization for Sigmoid (output layer)
std2 = 2.0 ** 0.5 / (n_hidden + n_output) ** 0.5
W2 = torch.randn(n_output, n_hidden) * std2

def forward(X):
    z1 = X @ W1.T
    a1 = relu(z1)
    z2 = a1 @ W2.T
    a2 = sigmoid(z2)
    return a2.squeeze()

# Normalize input to [0,1]
X_train = torch.tensor(data.iloc[:, 1:].values, dtype=torch.float32) / 255.0
y_train = torch.tensor(data.iloc[:, 0].values, dtype=torch.float32)

# Binary Cross-Entropy Loss for first 64 samples
X_batch = X_train[:64]
y_batch = y_train[:64]
y_hat = forward(X_batch)
eps = 1e-7
loss = -torch.mean(y_batch * torch.log(y_hat + eps) + (1 - y_batch) * torch.log(1 - y_hat + eps))
print(f"Loss: {loss.item():.3f}")

# Accuracy
correct = sum(1 for i in range(len(y_batch)) if (1.0 if y_hat[i] >= 0.5 else 0.0) == y_batch[i])
print(f"Accuracy: {correct / len(y_batch):.3f}")
