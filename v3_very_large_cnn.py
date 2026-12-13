import torch
import torch.nn as nn
import torch.nn.functional as F

# Same as v2 right now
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