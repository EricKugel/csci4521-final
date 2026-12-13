import torch
import torch.nn as nn
import torch.nn.functional as F

"""
Took about an hour and a half on MSI

num_epochs = 10
print_interval = 1
learning_rate = 0.015
batch_size = 172
num_kernels = 32
image_w, image_h = 1024, 1024
n_classes = 15

100%|██████████| 453/453 [09:14<00:00,  1.22s/it]

Epoch [1/10], Train Loss: 0.3535, Test Loss: 0.2241

100%|██████████| 453/453 [09:21<00:00,  1.24s/it]

Epoch [2/10], Train Loss: 0.1908, Test Loss: 0.2209

100%|██████████| 453/453 [09:03<00:00,  1.20s/it]

Epoch [3/10], Train Loss: 0.1897, Test Loss: 0.2234

100%|██████████| 453/453 [08:58<00:00,  1.19s/it]

Epoch [4/10], Train Loss: 0.1886, Test Loss: 0.2171

100%|██████████| 453/453 [08:56<00:00,  1.19s/it]

Epoch [5/10], Train Loss: 0.1868, Test Loss: 0.2248

100%|██████████| 453/453 [09:03<00:00,  1.20s/it]

Epoch [6/10], Train Loss: 0.1865, Test Loss: 0.2157

100%|██████████| 453/453 [08:58<00:00,  1.19s/it]

Epoch [7/10], Train Loss: 0.1852, Test Loss: 0.2172

100%|██████████| 453/453 [08:54<00:00,  1.18s/it]

Epoch [8/10], Train Loss: 0.1852, Test Loss: 0.2205

100%|██████████| 453/453 [08:44<00:00,  1.16s/it]

Epoch [9/10], Train Loss: 0.1846, Test Loss: 0.2173

100%|██████████| 453/453 [08:36<00:00,  1.14s/it]

Epoch [10/10], Train Loss: 0.1838, Test Loss: 0.2282

Train Set: Accuracy: 45221/77871 (58.1%)

Val Set: Accuracy: 3971/8653 (45.9%)

"""
class CNN(nn.Module):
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