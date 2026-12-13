import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.transforms import v2

"""
Stopped early after ~7 hours on MSI since it was clearly overfitting.
Let's hope the model saving process works correctly.
num_epochs = 10
print_interval = 1
learning_rate = 0.015
batch_size = 22
num_kernels = 32
image_w, image_h = 1024, 1024
n_classes = 15

100%|██████████| 3540/3540 [1:03:16<00:00,  1.07s/it]

Epoch [1/10], Train Loss: 0.1797, Test Loss: 0.2082

100%|██████████| 3540/3540 [1:04:30<00:00,  1.09s/it]

Epoch [2/10], Train Loss: 0.1702, Test Loss: 0.2045

100%|██████████| 3540/3540 [1:03:36<00:00,  1.08s/it]

Epoch [3/10], Train Loss: 0.1651, Test Loss: 0.2039

100%|██████████| 3540/3540 [1:01:54<00:00,  1.05s/it]

Epoch [4/10], Train Loss: 0.1608, Test Loss: 0.1972

100%|██████████| 3540/3540 [1:01:41<00:00,  1.05s/it]

Epoch [5/10], Train Loss: 0.1563, Test Loss: 0.2003

100%|██████████| 3540/3540 [1:02:42<00:00,  1.06s/it]

Epoch [6/10], Train Loss: 0.1509, Test Loss: 0.2062

100%|██████████| 3540/3540 [1:02:08<00:00,  1.05s/it]

Epoch [7/10], Train Loss: 0.1442, Test Loss: 0.2107

 39%|███▉      | 1381/3540 [24:08<37:44,  1.05s/it] 
"""

# I don't know if this is fine tuning all weights or just the linear layer.
class CNN(nn.Module):
    def __init__(self, img_w, img_h, _, num_classes):
        super().__init__()
        self.resnet50 = torch.hub.load('pytorch/vision:v0.10.0', 'resnet50', pretrained=True).to("cuda")
        self.convert_to_resnet50 = v2.Compose([
            v2.RGB(), # Expand the dim 1 to dim 3
            v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]), # I guess res net likes it normalized with these
            v2.ToDtype(torch.float32) # Can't use float16
        ])
        self.prediction_layer = nn.Linear(1000, num_classes, device="cuda") # Maybe if this underfits add another linear layer with relu in between
        
    def forward(self, x):
        x = self.convert_to_resnet50(x) # Really should preprocess all the data once before...
        x = self.resnet50(x)
        return self.prediction_layer(x)