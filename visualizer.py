import pickle
import matplotlib.pyplot as plt
import numpy as np

def plot_convergence(convergence_histories, algorithm_name, output_file=None, alpha=0.1, color='blue'):
    """
    Plot all convergence curves in one figure

    Args:
        convergence_histories: List of convergence histories (one per run)
        algorithm_name: Name of the algorithm (e.g., "Genetic Algorithm")
        output_file: Path to save the figure (if None, will show instead)
        alpha: Transparency level for individual curves (0-1)
        color: Color for the convergence curves
    """
    plt.figure(figsize=(12, 8))

    # Plot each convergence curve
    for i, history in enumerate(convergence_histories):
        plt.plot(history, color=color, alpha=alpha, linewidth=0.5)

    # Calculate and plot the mean convergence curve
    # Handle different lengths by padding or truncating
    max_len = max(len(h) for h in convergence_histories)

    # Pad shorter histories with their final value
    padded_histories = []
    for history in convergence_histories:
        if len(history) < max_len:
            padded = list(history) + [history[-1]] * (max_len - len(history))
        else:
            padded = history[:max_len]
        padded_histories.append(padded)

    # Calculate mean and std
    mean_history = np.mean(padded_histories, axis=0)
    std_history = np.std(padded_histories, axis=0)

    # Plot mean with thicker line
    plt.plot(mean_history, color='red', linewidth=2.5, label='Mean', zorder=10)

    # Add confidence interval (mean ± std)
    generations = np.arange(len(mean_history))
    plt.fill_between(generations,
                     mean_history - std_history,
                     mean_history + std_history,
                     color='red', alpha=0.2, label='±1 Std Dev')

    plt.xlabel('Generation/Iteration', fontsize=14)
    plt.ylabel('Best Fitness (Total Distance)', fontsize=14)
    plt.title(f'{algorithm_name} - Convergence Curves ({len(convergence_histories)} runs)', fontsize=16, fontweight='bold')
    plt.grid(True, alpha=0.3, linestyle='--')
    plt.legend(fontsize=12, loc='upper right')

    # Format y-axis with appropriate tick intervals
    from matplotlib.ticker import MaxNLocator
    ax = plt.gca()
    ax.yaxis.set_major_locator(MaxNLocator(nbins=10, integer=False))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{int(y):,}'))

    plt.tight_layout()

    if output_file:
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"Saved figure to {output_file}")
    else:
        plt.show()

    plt.close()

def plot_convergence_comparison(ga_histories, sa_histories, output_file=None):
    """
    Plot GA and SA convergence curves side by side for comparison

    Args:
        ga_histories: List of GA convergence histories
        sa_histories: List of SA convergence histories
        output_file: Path to save the figure (if None, will show instead)
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8))

    # Plot GA convergences
    for history in ga_histories:
        ax1.plot(history, color='blue', alpha=0.1, linewidth=0.5)

    # Calculate GA mean
    max_len_ga = max(len(h) for h in ga_histories)
    padded_ga = []
    for history in ga_histories:
        if len(history) < max_len_ga:
            padded = list(history) + [history[-1]] * (max_len_ga - len(history))
        else:
            padded = history[:max_len_ga]
        padded_ga.append(padded)
    mean_ga = np.mean(padded_ga, axis=0)
    std_ga = np.std(padded_ga, axis=0)

    ax1.plot(mean_ga, color='red', linewidth=2.5, label='Mean', zorder=10)
    generations_ga = np.arange(len(mean_ga))
    ax1.fill_between(generations_ga, mean_ga - std_ga, mean_ga + std_ga,
                     color='red', alpha=0.2, label='±1 Std Dev')

    ax1.set_xlabel('Generation', fontsize=14)
    ax1.set_ylabel('Best Fitness (Total Distance)', fontsize=14)
    ax1.set_title(f'Genetic Algorithm ({len(ga_histories)} runs)', fontsize=16, fontweight='bold')
    ax1.grid(True, alpha=0.3, linestyle='--')
    ax1.legend(fontsize=12)

    # Plot SA convergences
    for history in sa_histories:
        ax2.plot(history, color='green', alpha=0.1, linewidth=0.5)

    # Calculate SA mean
    max_len_sa = max(len(h) for h in sa_histories)
    padded_sa = []
    for history in sa_histories:
        if len(history) < max_len_sa:
            padded = list(history) + [history[-1]] * (max_len_sa - len(history))
        else:
            padded = history[:max_len_sa]
        padded_sa.append(padded)
    mean_sa = np.mean(padded_sa, axis=0)
    std_sa = np.std(padded_sa, axis=0)

    ax2.plot(mean_sa, color='red', linewidth=2.5, label='Mean', zorder=10)
    iterations_sa = np.arange(len(mean_sa))
    ax2.fill_between(iterations_sa, mean_sa - std_sa, mean_sa + std_sa,
                     color='red', alpha=0.2, label='±1 Std Dev')

    ax2.set_xlabel('Iteration', fontsize=14)
    ax2.set_ylabel('Best Fitness (Total Distance)', fontsize=14)
    ax2.set_title(f'Simulated Annealing ({len(sa_histories)} runs)', fontsize=16, fontweight='bold')
    ax2.grid(True, alpha=0.3, linestyle='--')
    ax2.legend(fontsize=12)

    plt.tight_layout()

    if output_file:
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"Saved comparison figure to {output_file}")
    else:
        plt.show()

    plt.close()

def plot_performance_statistics(csv_file, algorithm_name, output_file=None):
    """
    Plot performance statistics from CSV file

    Args:
        csv_file: Path to performance CSV file
        algorithm_name: Name of the algorithm
        output_file: Path to save the figure (if None, will show instead)
    """
    import csv

    # Read CSV data
    with open(csv_file, 'r') as f:
        reader = csv.DictReader(f)
        data = list(reader)

    best_distances = [float(row['Best Distance']) for row in data]
    accuracies = [float(row['Accuracy']) for row in data]
    times = [float(row['Time (s)']) for row in data]

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # Best distances histogram
    axes[0, 0].hist(best_distances, bins=50, color='skyblue', edgecolor='black', alpha=0.7)
    axes[0, 0].set_xlabel('Best Distance', fontsize=12)
    axes[0, 0].set_ylabel('Frequency', fontsize=12)
    axes[0, 0].set_title('Distribution of Best Distances', fontsize=14, fontweight='bold')
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].axvline(np.mean(best_distances), color='red', linestyle='--', linewidth=2, label=f'Mean: {np.mean(best_distances):.2f}')
    axes[0, 0].legend()

    # Accuracy histogram
    axes[0, 1].hist(accuracies, bins=50, color='lightgreen', edgecolor='black', alpha=0.7)
    axes[0, 1].set_xlabel('Accuracy', fontsize=12)
    axes[0, 1].set_ylabel('Frequency', fontsize=12)
    axes[0, 1].set_title('Distribution of Accuracy', fontsize=14, fontweight='bold')
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].axvline(np.mean(accuracies), color='red', linestyle='--', linewidth=2, label=f'Mean: {np.mean(accuracies):.4f}')
    axes[0, 1].legend()

    # Time histogram
    axes[1, 0].hist(times, bins=50, color='lightcoral', edgecolor='black', alpha=0.7)
    axes[1, 0].set_xlabel('Computation Time (s)', fontsize=12)
    axes[1, 0].set_ylabel('Frequency', fontsize=12)
    axes[1, 0].set_title('Distribution of Computation Times', fontsize=14, fontweight='bold')
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].axvline(np.mean(times), color='red', linestyle='--', linewidth=2, label=f'Mean: {np.mean(times):.2f}s')
    axes[1, 0].legend()

    # Best distance vs time scatter
    axes[1, 1].scatter(times, best_distances, alpha=0.5, s=20)
    axes[1, 1].set_xlabel('Computation Time (s)', fontsize=12)
    axes[1, 1].set_ylabel('Best Distance', fontsize=12)
    axes[1, 1].set_title('Best Distance vs Computation Time', fontsize=14, fontweight='bold')
    axes[1, 1].grid(True, alpha=0.3)

    fig.suptitle(f'{algorithm_name} - Performance Statistics', fontsize=16, fontweight='bold', y=1.00)
    plt.tight_layout()

    if output_file:
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"Saved statistics figure to {output_file}")
    else:
        plt.show()

    plt.close()

def main():
    """Main function to generate all visualization plots"""

    print("="*70)
    print("Generating Visualization Plots")
    print("="*70)

    # Load convergence histories
    print("\nLoading convergence data...")
    with open('Results/GA_convergence_histories.pkl', 'rb') as f:
        ga_convergences = pickle.load(f)

    with open('Results/SA_convergence_histories.pkl', 'rb') as f:
        sa_convergences = pickle.load(f)

    print(f"Loaded {len(ga_convergences)} GA convergence histories")
    print(f"Loaded {len(sa_convergences)} SA convergence histories")

    # Plot GA convergence curves
    print("\nGenerating GA convergence plot...")
    plot_convergence(ga_convergences,
                    "Genetic Algorithm",
                    output_file="Output_Image/GA_convergence_plot.png",
                    color='blue')

    # Plot SA convergence curves
    print("Generating SA convergence plot...")
    plot_convergence(sa_convergences,
                    "Simulated Annealing",
                    output_file="Output_Image/SA_convergence_plot.png",
                    color='green')

    # Plot side-by-side comparison
    print("Generating comparison plot...")
    plot_convergence_comparison(ga_convergences,
                               sa_convergences,
                               output_file="Output_Image/convergence_comparison.png")

    # Plot performance statistics
    # print("Generating GA performance statistics...")
    # plot_performance_statistics("Results/GA_performances.csv",
    #                            "Genetic Algorithm",
    #                            output_file="Output_Image/GA_statistics.png")

    # print("Generating SA performance statistics...")
    # plot_performance_statistics("Results/SA_performances.csv",
    #                            "Simulated Annealing",
    #                            output_file="Output_Image/SA_statistics.png")

    print("\n" + "="*70)
    print("All plots generated successfully!")
    print("="*70)
    print("\nGenerated files:")
    print("  - Output_Image/GA_convergence_plot.png")
    print("  - Output_Image/SA_convergence_plot.png")
    print("  - Output_Image/convergence_comparison.png")
    print("  - Output_Image/GA_statistics.png")
    print("  - Output_Image/SA_statistics.png")
    print()

if __name__ == "__main__":
    main()
