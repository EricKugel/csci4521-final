import pandas as pd

import seaborn as sns
import matplotlib.pyplot as plt

train_losses = {"Epoch": range(1, 11),
                "Simple CNN":[.3535, .1908, .1897, .1886, .1868, .1865, .1852, .1852, .1846, .1838],
                "Deep CNN":[.2065, .1888, .1926, .1863, .1850, .1850, .1841, .1839, .1842, .1854],
                "ResNet50":[.1797, .1702, .1651, .1608, .1563, .1509, .1442, float("nan"), float("nan"), float("nan")],
                "Vision Transformer":[2.5673, .1993, .1979, .1991, .2054, .1966, .1968, .1981, .1988, .1990]}

validation_losses = {"Epoch": range(1, 11),
                     "Simple CNN":[.2241, .2209, .2234, .2171, .2248, .2157, .2172, .2205, .2173, .2282],
                     "Deep CNN":[.2262, .2208, .2196, .2157, .2188, .2167, .2182, .2227, .4192, .2180],
                     "ResNet50":[.2082, .2045, .2039, .1972, .2003, .2062, .2107, float("nan"), float("nan"), float("nan")],
                     "Vision Transformer":[.2643, .2708, .2448, .2590, .2248, .2384, .2451, .4384, .2288, .2438]}

fig, axes = plt.subplots(1, 2, figsize=(6.6,2.9), sharey=True)
axes[0].set_ylim(0.13,0.46)
axes[0].set_title("Training Loss")
axes[1].set_title("Validation Loss")

train_df = pd.DataFrame(train_losses).melt("Epoch", var_name="Model", value_name="BCE Loss")
validation_df = pd.DataFrame(validation_losses).melt("Epoch", var_name="Model", value_name="BCE Loss")

with sns.plotting_context({"legend.fontsize": "small"}):
    sns.lineplot(train_df, x="Epoch", y = "BCE Loss", hue = "Model", palette = "Dark2", ax=axes[0])
    sns.lineplot(validation_df, x="Epoch", y="BCE Loss", hue = "Model", palette = "Dark2", ax=axes[1])

plt.tight_layout()
plt.savefig("figures/loss_curves.pdf")