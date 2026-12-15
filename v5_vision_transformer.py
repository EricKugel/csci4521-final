import torch
import torch.nn as nn
import torch.nn.functional as F

# https://doi.org/10.1038/s41467-022-31514-x uses 12 transformer layers. Let's try that.

# Adapted from https://www.geeksforgeeks.org/deep-learning/building-a-vision-transformer-from-scratch-in-pytorch/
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
