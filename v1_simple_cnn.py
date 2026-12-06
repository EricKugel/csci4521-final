import torch
import torch.nn as nn
import torch.nn.functional as F

"""
Results on my computer with...
num_epochs = 10
print_interval = 1
learning_rate = 0.01
batch_size = 512
num_kernels = 8

Epoch [1/10], Train Loss: 0.2123, Test Loss: 0.2249
Epoch [2/10], Train Loss: 0.1912, Test Loss: 0.2288
Epoch [3/10], Train Loss: 0.1905, Test Loss: 0.2206
Epoch [4/10], Train Loss: 0.1895, Test Loss: 0.2248
Epoch [5/10], Train Loss: 0.1893, Test Loss: 0.2188
Epoch [6/10], Train Loss: 0.1885, Test Loss: 0.2176
Epoch [7/10], Train Loss: 0.1880, Test Loss: 0.2219
Epoch [8/10], Train Loss: 0.1876, Test Loss: 0.2192
Epoch [9/10], Train Loss: 0.1870, Test Loss: 0.2271
Epoch [10/10], Train Loss: 0.1871, Test Loss: 0.2248

Train Set: Accuracy: 44474/77871 (57.1%)

Val Set: Accuracy: 3837/8653 (44.3%)
"""
class SimpleCNN(nn.Module):
    def __init__(self, img_w, img_h, num_kernels, num_classes): #lets assume 28x28 image, hidden_channels = 4
        super().__init__()
        self.conv1 = nn.Conv2d(1, num_kernels, kernel_size=3, dtype=torch.float16, device="cuda")       #28x28 -> 26x26 x 4
        self.flattened_dim = ((img_w-2)*(img_h-2)) * num_kernels    #26x26x4-> 2704
        self.linear1 = nn.Linear(self.flattened_dim, num_classes, dtype=torch.float16, device="cuda")   #2704 -> 10

    def forward(self, x):       # Forward pass which defines how the layers relate the input x to the output out
        x = self.conv1(x)
        x = F.relu(x) # Very important!
        x = x.view(-1, self.flattened_dim)
        x = self.linear1(x)
        return x