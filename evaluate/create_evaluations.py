import sklearn.metrics as metrics
import torch
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from collections import defaultdict

THRESHOLD = -3

models = ["v1_simple_cnn", "v2_larger_cnn", "v4_resnet50_cnn", "v5_vision_transformer"]
alias = {"v1_simple_cnn": "Simple CNN", "v2_larger_cnn": "Deep CNN", "v4_resnet50_cnn": "ResNet50", "v5_vision_transformer": "Vision Transformer"}

for model_name in models:
    logits = torch.load(f"saved_predictions/{model_name}.pt").to(torch.float32)
    target = torch.load(f"saved_predictions/target.pt").to(torch.float32)

    roc_data = {}
    metrics_data = defaultdict(dict)

    for i, disease in enumerate(("No Finding", "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass", "Nodule", "Pneumonia", "Pneumothorax", "Consolidation", "Edema", "Emphysema", "Fibrosis", "Pleural_Thickening", "Hernia")): # Order taken from the paper
        actual = logits[:, i]
        expected = target[:, i]

        # Adapted from my hw 4 solution
        fpr, tpr, thresholds = metrics.roc_curve(expected, actual)
        auc = round(metrics.auc(fpr, tpr), 4)

        fpr, tpr = np.expand_dims(fpr, 1), np.expand_dims(tpr, 1)
        roc = np.concat((fpr, tpr), axis=1)
        roc_data[disease] = roc

        p,r,f,_ = metrics.precision_recall_fscore_support(expected, actual > THRESHOLD, average="binary", zero_division=0)
        p, r, f = [round(thing, 4) for thing in (p, r, f)]
        metrics_data[disease] = (auc, p, r, f)

    frames = []
    for disease, roc in roc_data.items():
        if disease not in ("Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass", "Nodule", "Pneumonia", "Pneumothorax"):
            continue
        auc = metrics.auc(roc[:, 0], roc[:, 1])
        frames.append(pd.DataFrame({
            "fpr": roc[:, 0],
            "tpr": roc[:, 1],
            "disease": f"{disease}",
        }))
    df = pd.concat(frames, ignore_index=True)

    fig, ax = plt.subplots(figsize=(5, 5))
    sns.lineplot(
        data=df, x="fpr", y="tpr", hue="disease",
        estimator=None, sort=False, ax=ax,
    )
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Chance")
    ax.set(xlabel="False positive rate", ylabel="True positive rate",
        title=f"ROC curves: {alias[model_name]}", xlim=(0, 1), ylim=(0, 1.02))
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
    fig.savefig(f"results/{model_name}_roc.png", dpi=300, bbox_inches="tight")
    # plt.show()

    # metrics_df = pd.DataFrame(metrics_data, index=["auc", "precision", "recall", "f1 score"])
    # metrics_df.to_csv(f"results/{model_name}_metrics.csv")
