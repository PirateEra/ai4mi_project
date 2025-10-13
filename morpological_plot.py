import matplotlib.pyplot as plt
import numpy as np

# --- Data ---
experiments = ["Baseline", "Morphological", "CCA"]

# Mean Dice per class for each experiment
dice_scores = np.array([
    [0.9989, 0.5737, 0.9172, 0.7864, 0.8408],  # baseline
    [0.9990, 0.5739, 0.9211, 0.7861, 0.8441],  # morphological
    [0.9989, 0.5743, 0.9182, 0.7895, 0.8406],  # CCA
])

# Standard deviations
dice_std = np.array([
    [0.0000, 0.0056, 0.0028, 0.0110, 0.0065],
    [0.0,    0.0075, 0.0019, 0.0132, 0.0074],
    [0.0,    0.0042, 0.0026, 0.0122, 0.0072],
])

# --- Plot setup ---
n_classes = dice_scores.shape[1]
class_labels = [f"Class {i+1}" for i in range(n_classes)]
x = np.arange(len(experiments))  # x positions for groups
bar_width = 0.13                 # width of each bar
colors = plt.cm.tab10(np.linspace(0, 1, n_classes))  # distinct colors

fig, ax = plt.subplots(figsize=(10, 6))

# --- Plot bars ---
for i in range(n_classes):
    ax.bar(
        x + i * bar_width - (n_classes / 2) * bar_width + bar_width / 2,
        dice_scores[:, i],
        width=bar_width,
        color=colors[i],
        label=class_labels[i],
        yerr=dice_std[:, i],
        capsize=3,
    )

# --- Labels and styling ---
ax.set_xlabel("Experiment", fontsize=12)
ax.set_ylabel("Mean 3D Dice per Class", fontsize=12)
ax.set_title("Per-Class Dice Scores Comparison", fontsize=14, weight='bold')
ax.set_xticks(x)
ax.set_xticklabels(experiments, fontsize=11)
ax.set_ylim(0.5, 1.05)
ax.legend(title="Classes")
ax.grid(axis="y", linestyle="--", alpha=0.6)

plt.tight_layout()
plt.show()
