from collections import OrderedDict

import torch
import pandas as pd

import seaborn as sns
import matplotlib.pyplot as plt

CLASSES = ("No Finding", "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass", "Nodule", "Pneumonia", "Pneumothorax", "Consolidation", "Edema", "Emphysema", "Fibrosis", "Pleural Thickening", "Hernia") # Order taken from the paper

# Class balance
target = torch.load("saved_predictions/target.pt")
occurences = torch.sum(target, dim=0)

occurence_data = OrderedDict()
for occurence, disease in sorted(zip(occurences, CLASSES), reverse=True):
    occurence_data[disease] = [occurence.item()]

df = pd.DataFrame(occurence_data)

fig,ax=plt.subplots(figsize=(6,3.6))
sns.barplot(df, orient="h", palette = "Spectral_r")

ax.set_xlabel("Occurences of each disease in the test set")

plt.tight_layout()
plt.savefig("figures/prevalence.pdf")