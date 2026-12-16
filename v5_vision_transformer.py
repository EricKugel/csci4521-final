import torch
import torch.nn as nn
import torch.nn.functional as F

"""
Results in 16 hours on MSI with...
num_epochs = 10
print_interval = 1
learning_rate = 0.01
image_w, image_h = 1024, 1024
n_classes = 15
patch_size=16
embed_dim=768


Processed data found - skipping raw data download

100%|██████████| 2164/2164 [1:30:20<00:00,  2.50s/it]

Epoch [1/10], Train Loss: 2.5673, Test Loss: 0.2643

100%|██████████| 2164/2164 [1:29:52<00:00,  2.49s/it]

Epoch [2/10], Train Loss: 0.1993, Test Loss: 0.2708

100%|██████████| 2164/2164 [1:27:35<00:00,  2.43s/it]

Epoch [3/10], Train Loss: 0.1979, Test Loss: 0.2448

100%|██████████| 2164/2164 [1:27:55<00:00,  2.44s/it]

Epoch [4/10], Train Loss: 0.1991, Test Loss: 0.2590

100%|██████████| 2164/2164 [1:27:08<00:00,  2.42s/it]

Epoch [5/10], Train Loss: 0.2054, Test Loss: 0.2248

100%|██████████| 2164/2164 [1:27:26<00:00,  2.42s/it]

Epoch [6/10], Train Loss: 0.1966, Test Loss: 0.2384

100%|██████████| 2164/2164 [1:32:39<00:00,  2.57s/it]

Epoch [7/10], Train Loss: 0.1968, Test Loss: 0.2451

100%|██████████| 2164/2164 [1:35:17<00:00,  2.64s/it]

Epoch [8/10], Train Loss: 0.1981, Test Loss: 0.4384

100%|██████████| 2164/2164 [1:40:17<00:00,  2.78s/it]

Epoch [9/10], Train Loss: 0.1988, Test Loss: 0.2288

100%|██████████| 2164/2164 [1:41:01<00:00,  2.80s/it]

Epoch [10/10], Train Loss: 0.1990, Test Loss: 0.2438

Train Set: Accuracy: 46376/77871 (59.6%)

Val Set: Accuracy: 4124/8653 (47.7%)
"""

# https://doi.org/10.1038/s41467-022-31514-x uses 12 transformer layers. Let's try that.

# PositionalEncoding adapted from https://www.geeksforgeeks.org/deep-learning/building-a-vision-transformer-from-scratch-in-pytorch/
class PositionalEncoding(nn.Module):
    def __init__(self, embed_dim, seq_len):
        super().__init__()
        # Adds a learnable parameter representing where in the image this comes from
        self.pos_embed = nn.Parameter(torch.randn(1, seq_len, embed_dim)).to(torch.float16).to("cuda")

    def forward(self, x):
        # We don't even need to keep it separated, just adding it should be 
        # enough for it to learn some positoning
        return x + self.pos_embed

class ViT(nn.Module):
    def __init__(self, img_w, img_h, patch_size, embed_dim, num_classes, depth=12):
        super().__init__()
        num_patches = (img_w // patch_size) * (img_h // patch_size)

        # referenced sangjoon-park-AI-Can-Self-Evolve-a3fb86d for the patch embedding code
        # Easiest way to increase flexibility is by varying embed_dim.
        self.proj = nn.Conv2d(1, embed_dim, kernel_size=patch_size, stride=patch_size, dtype=torch.float16, device="cuda")
        self.positional_encoding = PositionalEncoding(embed_dim, num_patches)
    
        transformer_layer = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=8, batch_first=True, dtype=torch.float16, device="cuda")
        self.transformer_encoder = nn.TransformerEncoder(transformer_layer, num_layers=depth)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(num_patches * embed_dim, num_classes, dtype=torch.float16, device="cuda")
        )
        
    def forward(self, x):       # Forward pass which defines how the layers relate the input x to the output out
        # Here x has shape batch_size, 1 channel (grey), img_h, img_w
        x = self.proj(x)
        # x has shape batch_size, embed_dim, num_patches, num_patches
        x = x.flatten(2)
        # x has shape batch_size, embed_dim, num_patches^2
        x = x.transpose(1, 2)
        # x has shape batch_size, num_patches^2, embed_dim

        x = self.positional_encoding(x)
        x = self.transformer_encoder(x)
        
        x = self.head(x)
        
        return x
