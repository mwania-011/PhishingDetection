import json
import matplotlib.pyplot as plt

def plot_federated_learning_results(results_file="fl_results.json"):
    """
    Loads the federated learning results from a JSON file and plots the performance.
    """
    with open(results_file, "r") as f:
        history = json.load(f)

    # Extract the centralized F1-score from the metrics history
    # The data is stored as a list of tuples: [(round, metric), ...]
    rounds = [item[0] for item in history["metrics_centralized"]["f1"]]
    f1_scores = [item[1] for item in history["metrics_centralized"]["f1"]]

    plt.figure(figsize=(10, 6))
    plt.plot(rounds, f1_scores, marker='o', linestyle='-', color='b')
    plt.title("Federated Learning Performance", fontsize=16)
    plt.xlabel("Federated Round", fontsize=12)
    plt.ylabel("F1-Score (Centralized Evaluation)", fontsize=12)
    plt.xticks(rounds)
    plt.grid(True)
    plt.ylim(min(f1_scores) - 0.01, 1.01) # Set y-axis limits for clarity
    
    # Save the plot to a file
    plot_filename = "federated_learning_performance.png"
    plt.savefig(plot_filename)
    
    print(f"Plot saved to {plot_filename}")
    plt.show()

if __name__ == "__main__":
    plot_federated_learning_results()
