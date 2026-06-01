#!/usr/bin/env python3
# plot_performance_and_crosslingual.py
# Creates two publication-ready PNGs:
#  - performance_comparison.png (Table I)
#  - crosslingual_validation.png (Table II)

import matplotlib
matplotlib.use("Agg")  # safe for headless servers
import matplotlib.pyplot as plt
import numpy as np

def plot_performance_comparison(outpath="performance_comparison.png"):
    # Data from Table I
    metrics = ["Accuracy", "F1-Score", "Model Size (MB)", "Avg. Inference (ms)"]
    teacher = [0.9965, 0.9965, 1081.81, 0.47]
    student = [0.9809, 0.9808, 222.43, 0.97]

    x = np.arange(len(metrics))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10,5))
    bars1 = ax.bar(x - width/2, teacher, width, label="Teacher (XLM-R)", edgecolor="black")
    bars2 = ax.bar(x + width/2, student, width, label="Student (MobileBERT)", edgecolor="black", hatch="//")

    ax.set_ylabel("Value", fontsize=11)
    ax.set_title("Performance and Efficiency Comparison", fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, rotation=15, fontsize=10)
    ax.legend(fontsize=10, loc="upper left")

    # Annotate values with smart formatting
    for bars in (bars1, bars2):
        for bar in bars:
            height = bar.get_height()
            if height <= 1.5:
                label = f"{height:.3f}"
            elif height < 100:
                label = f"{height:.2f}"
            else:
                label = f"{height:.0f}"
            ax.text(bar.get_x() + bar.get_width()/2, height + (0.02 if height < 2 else height*0.02),
                    label, ha='center', va='bottom', fontsize=9)

    ax.set_ylim(0, max(max(teacher), max(student)) * 1.12)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    fig.savefig(outpath, dpi=300)
    plt.close(fig)
    print(f"Saved {outpath}")

def plot_crosslingual_validation(outpath="crosslingual_validation.png"):
    # Data from Table II
    languages = ["Korean", "Spanish", "Turkish"]
    accuracy = [94, 75, 87]         # as percent
    f1 = [0.96, 0.79, 0.87]
    recall = [0.77, 0.88, 0.80]
    precision = [0.16, 0.34, 0.95]

    # Normalize percentage-like metrics for plotting on same scale as others (0-1)
    # We'll plot accuracy as percentage on secondary y-axis to preserve scale clarity.
    x = np.arange(len(languages))
    width = 0.18

    fig, ax = plt.subplots(figsize=(10,5))

    bars_acc = ax.bar(x - 1.5*width, accuracy, width, label="Accuracy (%)", color="#7f7f7f", edgecolor="black")
    bars_f1 = ax.bar(x - 0.5*width, np.array(f1)*100, width, label="F1-Score (%)", color="#1f77b4", edgecolor="black")
    bars_recall = ax.bar(x + 0.5*width, np.array(recall)*100, width, label="Phishing Recall (%)", color="#2ca02c", edgecolor="black")
    bars_prec = ax.bar(x + 1.5*width, np.array(precision)*100, width, label="Phishing Precision (%)", color="#d62728", edgecolor="black")

    ax.set_ylabel("Percentage (%)", fontsize=11)
    ax.set_title("Zero-Shot Cross-Lingual Performance (percent)", fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels(languages, fontsize=11)
    ax.set_ylim(0, 105)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(fontsize=9, loc="upper left")

    # Annotate bars
    for bars in (bars_acc, bars_f1, bars_recall, bars_prec):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, h + 1.5, f"{h:.1f}", ha='center', va='bottom', fontsize=8)

    plt.tight_layout()
    fig.savefig(outpath, dpi=300)
    plt.close(fig)
    print(f"Saved {outpath}")

def main():
    plot_performance_comparison()
    plot_crosslingual_validation()

if __name__ == "__main__":
    main()
