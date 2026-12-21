import sklearn.metrics as metrics
import torch
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from collections import defaultdict
from tqdm import tqdm

models = ["v1_simple_cnn", "v2_larger_cnn", "v4_resnet50_cnn", "v5_vision_transformer"]
alias = {"v1_simple_cnn": "Simple CNN", "v2_larger_cnn": "Deep CNN", "v4_resnet50_cnn": "ResNet50", "v5_vision_transformer": "Vision Transformer"}

roc_data = defaultdict(list)
for model_name in models:
    logits = torch.load(f"saved_predictions/{model_name}.pt").to(torch.float32)
    target = torch.load(f"saved_predictions/target.pt").to(torch.float32)

    for i, disease in enumerate(("No Finding", "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass", "Nodule", "Pneumonia", "Pneumothorax", "Consolidation", "Edema", "Emphysema", "Fibrosis", "Pleural_Thickening", "Hernia")): # Order taken from the paper
        actual = logits[:, i]
        expected = target[:, i]
        fpr, tpr, _ = metrics.roc_curve(expected, actual)
        roc_data[disease].append(pd.DataFrame({
            "fpr": fpr,
            "tpr": tpr,
            "Model": alias[model_name]
        }))

fig, axes=plt.subplots(2, 4, figsize=(6.6,3.8), sharex=True, sharey=True)
for ax, disease in tqdm(zip(axes.flat, ("Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass", "Nodule", "Pneumonia", "Pneumothorax"))):
    ax.set_title(disease)
    ax.set_xlabel("FPR")
    ax.set_ylabel("TPR")
    df = pd.concat(roc_data[disease])
    sns.lineplot(df, x="fpr", y="tpr", hue="Model", ax=ax, palette="Dark2")

handles, labels = axes[0][0].get_legend_handles_labels()
fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.5, 0.01), ncols=4, frameon=False)
for ax in axes.flat:
    ax.get_legend().remove()

fig.tight_layout(rect=(0, 0.12, 1, 1))
plt.savefig("figures/out.png")
plt.savefig("figures/roc_grid.pdf")