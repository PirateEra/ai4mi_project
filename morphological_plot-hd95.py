import matplotlib.pyplot as plt
import numpy as np
import math

# --- Data ---
experiments = ["Baseline", "Morphological", "CCA"]

# Mean HD95 per class (NaN = class not evaluated)
hd95_scores = np.array([
    [np.nan, 10.3139, 9.1389, 10.2712, 8.9793],  # baseline
    [np.nan, 10.2306, 8.1658, 10.2881, 7.4822],  # morphological
    [np.nan, 11.6394, 8.1912, 9.7879, 8.2532],   # CCA
])

# Standard deviations
hd95_std = np.array([
    [np.nan, 0.0732, 1.0964, 1.5637, 0.6136],
    [np.nan, 0.8493, 0.4532, 0.6218, 0.4473],
    [np.nan, 0.6543, 0.4011, 0.2948, 0.1680],
])

# --- Plot setup ---
n_classes = hd95_scores.shape[1]
class_labels = [f"Class {i+1}" for i in range(n_classes)]
x = np.arange(len(experiments))
bar_width = 0.13

# Custom colors: red, yellow, green, blue, purple
colors = ["#e41a1c", "#ffdf00", "#4daf4a", "#377eb8", "#984ea3"]

fig, ax = plt.subplots(figsize=(10, 6))

# --- Plot bars ---
for i in range(n_classes):
    # Skip NaN values (e.g., class 1)
    valid = ~np.isnan(hd95_scores[:, i])
    bars = ax.bar(
        x[valid] + i * bar_width - (n_classes / 2) * bar_width + bar_width / 2,
        hd95_scores[valid, i],
        width=bar_width,
        color=colors[i],
        label=class_labels[i],
        yerr=hd95_std[valid, i],
        capsize=3,
    )
    # Add value labels
    for bar in bars:
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height + 0.1,
            f"{height:.2f}",
            ha="center",
            va="bottom",
            fontsize=9,
            rotation=90,
        )

# --- Labels and styling ---
ax.set_xlabel("Experiment", fontsize=12)
ax.set_ylabel("Mean 3D HD95 per Class", fontsize=12)
ax.set_title("Per-Class HD95 Scores Comparison", fontsize=14, weight='bold')
ax.set_xticks(x)
ax.set_xticklabels(experiments, fontsize=11)
ax.legend(title="Classes", ncol=2)
ax.grid(axis="y", linestyle="--", alpha=0.6)

# Set a nice y-limit (auto-scale but with padding)
ymax = np.nanmax(hd95_scores + hd95_std) + 1
ax.set_ylim(0, math.ceil(ymax))

plt.tight_layout()
plt.show()
