# Multiclass Deep Neural Network from Scratch
# Dataset: MNIST (10 classes)
# Architecture: 784 -> 100 (Sigmoid) -> 10 (Softmax)
# Loss: Cross-Entropy | Optimizer: SGD | Final Test Acc: 92.10%

import torch
import pandas as pd
import matplotlib.pyplot as plt
from google.colab import drive

drive.mount('/content/drive')

train_data = pd.read_csv('/content/drive/MyDrive/jieheng/255/mnist_train.csv')
test_data  = pd.read_csv('/content/drive/MyDrive/jieheng/255/mnist_test.csv')

X_train = torch.tensor(train_data.iloc[:, 1:].values, dtype=torch.float32) / 255.0
y_train = torch.tensor(train_data.iloc[:, 0].values, dtype=torch.long)
X_test  = torch.tensor(test_data.iloc[:, 1:].values, dtype=torch.float32) / 255.0
y_test  = torch.tensor(test_data.iloc[:, 0].values, dtype=torch.long)

def sigmoid(z):
    return 1.0 / (1.0 + torch.exp(-z))

def sigmoid_derivative(a):
    return a * (1.0 - a)

def softmax(z):
    z_shifted = z - z.max(dim=1, keepdim=True).values
    exp_z = torch.exp(z_shifted)
    return exp_z / exp_z.sum(dim=1, keepdim=True)

def initialize_parameters(input_size=784, hidden_size=100, output_size=10):
    torch.manual_seed(42)
    W1 = torch.randn(hidden_size, input_size) * (1.0 / input_size) ** 0.5
    b1 = torch.zeros(hidden_size, 1)
    W2 = torch.randn(output_size, hidden_size) * (1.0 / hidden_size) ** 0.5
    b2 = torch.zeros(output_size, 1)
    return {'W1': W1, 'b1': b1, 'W2': W2, 'b2': b2}

def forward_pass(X, params):
    W1, b1 = params['W1'], params['b1']
    W2, b2 = params['W2'], params['b2']
    Z1 = W1 @ X.T + b1
    A1 = sigmoid(Z1)
    Z2 = W2 @ A1 + b2
    A2 = softmax(Z2.T)
    cache = {'Z1': Z1, 'A1': A1, 'Z2': Z2, 'A2': A2, 'X': X}
    return A2, cache

def one_hot_encode(y, num_classes=10):
    one_hot = torch.zeros(y.shape[0], num_classes)
    one_hot[torch.arange(y.shape[0]), y] = 1.0
    return one_hot

def compute_loss(A2, y):
    m = y.shape[0]
    y_onehot = one_hot_encode(y)
    return (-torch.sum(y_onehot * torch.log(A2 + 1e-8)) / m).item()

def compute_accuracy(A2, y):
    return (torch.argmax(A2, dim=1) == y).float().mean().item()

def backward_pass(params, cache, y):
    W2 = params['W2']
    A1, A2, X = cache['A1'], cache['A2'], cache['X']
    m = y.shape[0]
    y_onehot = one_hot_encode(y)
    dZ2 = (A2 - y_onehot).T
    dW2 = (dZ2 @ A1.T) / m
    db2 = dZ2.sum(dim=1, keepdim=True) / m
    dA1 = W2.T @ dZ2
    dZ1 = dA1 * sigmoid_derivative(A1)
    dW1 = (dZ1 @ X) / m
    db1 = dZ1.sum(dim=1, keepdim=True) / m
    return {'dW1': dW1, 'db1': db1, 'dW2': dW2, 'db2': db2}

def update_parameters(params, gradients, learning_rate):
    for key in ['W1', 'b1', 'W2', 'b2']:
        params[key] = params[key] - learning_rate * gradients[f'd{key}']
    return params

# Training
LEARNING_RATE = 0.5
NUM_EPOCHS = 500
PRINT_EVERY = 50
params = initialize_parameters()

print(f"Training | lr={LEARNING_RATE} | epochs={NUM_EPOCHS}")
for epoch in range(1, NUM_EPOCHS + 1):
    A2_train, cache = forward_pass(X_train, params)
    loss = compute_loss(A2_train, y_train)
    gradients = backward_pass(params, cache, y_train)
    params = update_parameters(params, gradients, LEARNING_RATE)

    if epoch % PRINT_EVERY == 0 or epoch == 1:
        train_acc = compute_accuracy(A2_train, y_train)
        A2_test, _ = forward_pass(X_test, params)
        test_acc = compute_accuracy(A2_test, y_test)
        print(f"Epoch {epoch:5d} | Loss: {loss:.4f} | Train Acc: {train_acc:.4f} | Test Acc: {test_acc:.4f}")
