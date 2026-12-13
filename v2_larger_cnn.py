import torch
import torch.nn as nn
import torch.nn.functional as F

# NOTE: After seeing the file sizes of the saved models, it appears
# this is actually 0.25x the size of v1_simple_cnn. This must be because
# the linear layer is much smaller (?)

"""
Results on my MSI in ~2 hours with...
num_epochs = 10
print_interval = 1
learning_rate = 0.015
batch_size = 128
num_kernels = 32
image_w, image_h = 1024, 1024
n_classes = 15

100%|██████████| 609/609 [10:42<00:00,  1.06s/it]

Epoch [1/10], Train Loss: 0.2065, Test Loss: 0.2262

100%|██████████| 609/609 [10:52<00:00,  1.07s/it]

Epoch [2/10], Train Loss: 0.1888, Test Loss: 0.2208

100%|██████████| 609/609 [10:55<00:00,  1.08s/it]

Epoch [3/10], Train Loss: 0.1926, Test Loss: 0.2196

100%|██████████| 609/609 [10:58<00:00,  1.08s/it]

Epoch [4/10], Train Loss: 0.1863, Test Loss: 0.2157

100%|██████████| 609/609 [11:03<00:00,  1.09s/it]

Epoch [5/10], Train Loss: 0.1850, Test Loss: 0.2188

100%|██████████| 609/609 [11:04<00:00,  1.09s/it]

Epoch [6/10], Train Loss: 0.1850, Test Loss: 0.2167

100%|██████████| 609/609 [11:04<00:00,  1.09s/it]

Epoch [7/10], Train Loss: 0.1841, Test Loss: 0.2182

100%|██████████| 609/609 [11:05<00:00,  1.09s/it]

Epoch [8/10], Train Loss: 0.1839, Test Loss: 0.2227

100%|██████████| 609/609 [11:00<00:00,  1.08s/it]

Epoch [9/10], Train Loss: 0.1842, Test Loss: 0.4192

100%|██████████| 609/609 [11:01<00:00,  1.09s/it]

Epoch [10/10], Train Loss: 0.1854, Test Loss: 0.2180

Train Set: Accuracy: 34545/77871 (44.4%)

Val Set: Accuracy: 2615/8653 (30.2%)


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