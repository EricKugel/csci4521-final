import matplotlib.pyplot as plt
import seaborn as sns

import torch

models = ["v1_simple_cnn", "v2_larger_cnn", "v4_resnet50_cnn", "v5_vision_transformer"]

for model_name in models:
    roc = torch.load(f"results/{model_name}_roc.pt")
    plt.figure(figsize=(4, 4))

    sns.lineplot(roc)

    plt.savefig(f"results/{model_name}_roc.png")
    break
    