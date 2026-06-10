# Backpropagation from Scratch
# Dataset: MNIST (binary subset)
# Architecture: 784 -> 100 (ReLU) -> 1 (Sigmoid)
# Manually implements forward pass, loss, and backprop

import torch
import pandas as pd
from google.colab import drive

drive.mount('/content/drive')

train_data = pd.read_csv('/content/drive/MyDrive/jieheng/255/mnist_train_binary.csv')
test_data  = pd.read_csv('/content/drive/MyDrive/jieheng/255/mnist_test_binary.csv')

X_train = torch.tensor(train_data.iloc[:, 1:].values, dtype=torch.float32) / 255.0
y_train = torch.tensor(train_data.iloc[:, 0].values, dtype=torch.float32)
X_test  = torch.tensor(test_data.iloc[:, 1:].values, dtype=torch.float32) / 255.0
y_test  = torch.tensor(test_data.iloc[:, 0].values, dtype=torch.float32)

def sigmoid(z):
    return 1.0 / (1.0 + torch.exp(-z))

def relu(z):
    return torch.clamp(z, min=0)

def relu_grad(z):
    return (z > 0).float()

torch.manual_seed(0)
n_input, n_hidden, n_output = 784, 100, 1
std1 = 2.0 / (n_input + n_hidden) ** 0.5
W1 = torch.randn(n_hidden, n_input) * std1
std2 = 2.0 ** 0.5 / (n_hidden + n_output) ** 0.5
W2 = torch.randn(n_output, n_hidden) * std2

def forward(X):
    z1 = X @ W1.T
    a1 = relu(z1)
    z2 = a1 @ W2.T
    a2 = sigmoid(z2)
    return z1, a1, z2, a2

def compute_loss(y, y_hat):
    eps = 1e-7
    return -(1.0 / y.shape[0]) * torch.sum(
        y * torch.log(y_hat + eps) + (1 - y) * torch.log(1 - y_hat + eps)
    )

def compute_accuracy(y, y_hat):
    return ((y_hat >= 0.5).float() == y).float().mean().item()

def backward(X, y, z1, a1, z2, a2):
    m = X.shape[0]
    y = y.unsqueeze(1)
    dz2 = a2 - y
    dW2 = (1.0 / m) * (dz2.T @ a1)
    da1 = dz2 @ W2
    dz1 = da1 * relu_grad(z1)
    dW1 = (1.0 / m) * (dz1.T @ X)
    return dW1, dW2

# Training
learning_rate = 1.0
epochs = 100

for epoch in range(epochs):
    z1, a1, z2, a2 = forward(X_train)
    y_hat = a2.squeeze()
    loss = compute_loss(y_train, y_hat)
    dW1, dW2 = backward(X_train, y_train, z1, a1, z2, a2)
    W1 = W1 - learning_rate * dW1
    W2 = W2 - learning_rate * dW2

    if (epoch + 1) % 20 == 0 or epoch == 0:
        train_acc = compute_accuracy(y_train, y_hat)
        _, _, _, a2_test = forward(X_test)
        test_acc = compute_accuracy(y_test, a2_test.squeeze())
        print(f"Epoch {epoch+1:3d} | Loss: {loss.item():.4f} | Train Acc: {train_acc:.4f} | Test Acc: {test_acc:.4f}")
