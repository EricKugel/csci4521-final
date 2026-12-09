import torch
import torch.nn as nn
import torch.nn.functional as F

"""
Results on my MSI in ~5 minutes with...
num_epochs = 10
print_interval = 1
learning_rate = 0.01
batch_size = 1024
num_kernels = 32

Processed data found - skipping raw data download
Epoch [1/10], Train Loss: 0.2025, Test Loss: 0.2279
Epoch [2/10], Train Loss: 0.1941, Test Loss: 0.2291
Epoch [3/10], Train Loss: 0.1918, Test Loss: 0.2337
Epoch [4/10], Train Loss: 0.1911, Test Loss: 0.2242
Epoch [5/10], Train Loss: 0.1904, Test Loss: 0.2208
Epoch [6/10], Train Loss: 0.1889, Test Loss: 0.2296
Epoch [7/10], Train Loss: 0.1885, Test Loss: 0.2230
Epoch [8/10], Train Loss: 0.1883, Test Loss: 0.2266
Epoch [9/10], Train Loss: 0.1877, Test Loss: 0.2264
Epoch [10/10], Train Loss: 0.1880, Test Loss: 0.2212

Train Set: Accuracy: 40070/77871 (51.5%)

Val Set: Accuracy: 3280/8653 (37.9%)

"""

"""
I'm trying to copy the GoogLeNet architecture
https://www.geeksforgeeks.org/machine-learning/understanding-googlenet-model-cnn-architecture/
"""
class CNN(nn.Module):
    def __init__(self, img_w, img_h, num_kernels, num_classes): #lets assume 28x28 image, hidden_channels = 4
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(1, num_kernels, kernel_size=7, padding="same", dtype=torch.float16, device="cuda"),
            nn.MaxPool2d(2),
            nn.Conv2d(num_kernels, num_kernels, kernel_size=3, padding="same", dtype=torch.float16, device="cuda"),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear((img_w // 2) * (img_h // 2)* num_kernels, num_classes, dtype=torch.float16, device="cuda")
        )
    def forward(self, x):       # Forward pass which defines how the layers relate the input x to the output out
        return self.layers(x)