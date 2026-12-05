import matplotlib.pyplot as plt
import torch

def show_image_from_tensor(tensor: torch.Tensor, im_w = 1200, im_h = 1200):
    plt.figure(figsize=(2, 2))
    plt.imshow(tensor.permute(1, 2, 0), cmap="Greys_r")
    plt.savefig("output.png")