import matplotlib.pyplot as plt
import numpy as np

# Data from Table I
metrics = ["Accuracy", "F1-Score", "Model Size (MB)", "Avg. Inference (ms)"]
teacher = [0.9965, 0.9965, 1081.81, 0.47]
student = [0.9809, 0.9808, 222.43, 0.97]

x = np.arange(len(metrics))
width = 0.35

fig, ax = plt.subplots(figsize=(8,5))
bars1 = ax.bar(x - width/2, teacher, width, label="Teacher (XLM-R)")
bars2 = ax.bar(x + width/2, student, width, label="Student (MobileBERT)")

# Labels and formatting
ax.set_ylabel("Value")
ax.set_title("Performance and Efficiency Comparison")
ax.set_xticks(x)
ax.set_xticklabels(metrics, rotation=15)
ax.legend()

# Annotate values
for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, height + (0.02 if height<2 else height*0.02),
                f"{height:.2f}", ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plt.savefig("performance_comparison.png", dpi=300)
plt.show()
