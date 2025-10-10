import csv
import numpy as np
import city_generator
from genetic_algorithm import AirportGA
from simulated_annealing import AirportSA
import pickle
import os
import argparse
from multiprocessing import Pool, cpu_count
import time
from tqdm import tqdm

RESULT_DIR = './Results/'

def load_inputs(filename="inputs.csv"):
    inputs = np.genfromtxt(filename, delimiter=",", skip_header=1)
    return inputs

def process_single_instance(args):
    """Process a single instance with both GA and SA"""
    idx, no_cities, no_airports, rng_seed, verbose, total_instances = args

    N = int(no_cities)
    n = int(no_airports)

    # Generate cities with unique seed for reproducibility
    np.random.seed(rng_seed + idx)
    cities = city_generator.generate_n_cities(N)

    # Run Genetic Algorithm
    airport_GA = AirportGA(
        cities=cities,
        K=n,
        bounds=(0.0, 100.0, 0.0, 100.0),
        rng_seed=rng_seed + idx
    )
    _, best_distance_GA, timelapse_GA, convergence_GA = airport_GA.run(verbose=verbose)

    # Calculate accuracy and normalized time for GA
    accuracy_GA = best_distance_GA / (N*n)
    normalized_time_GA = timelapse_GA / (N*n)
    ga_performance = (best_distance_GA, accuracy_GA, timelapse_GA, normalized_time_GA)

    # Run Simulated Annealing
    airport_SA = AirportSA(
        cities=cities,
        K=n,
        bounds=(0.0, 100.0, 0.0, 100.0),
        rng_seed=rng_seed + idx,
        verbose=verbose
    )
    _, best_distance_SA, timelapse_SA, convergence_SA = airport_SA.run()

    # Calculate accuracy and normalized time for SA
    accuracy_SA = best_distance_SA / (N*n)
    normalized_time_SA = timelapse_SA / (N*n)
    sa_performance = (best_distance_SA, accuracy_SA, timelapse_SA, normalized_time_SA)

    return {
        'idx': idx,
        'ga_performance': ga_performance,
        'sa_performance': sa_performance,
        'ga_convergence': convergence_GA,
        'sa_convergence': convergence_SA
    }

def main():
    parser = argparse.ArgumentParser(description='Run airport optimization with multiprocessing on local machine')
    parser.add_argument('--workers', type=int, default=None,
                       help='Number of parallel workers (default: CPU count - 1)')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed for reproducibility (default: 42)')
    parser.add_argument('--verbose', action='store_true',
                       help='Print progress for each instance')
    parser.add_argument('--no-progress', action='store_true',
                       help='Disable progress bar')

    args = parser.parse_args()

    # Create results directory if it doesn't exist
    os.makedirs(RESULT_DIR, exist_ok=True)

    # Load inputs
    inputs = load_inputs()
    total_instances = len(inputs)

    # Determine number of workers
    if args.workers is not None:
        n_workers = args.workers
    else:
        # Use CPU count - 1 to leave one core free for system
        n_workers = max(1, cpu_count() - 1)

    print(f"\n{'='*70}")
    print(f"Airport Optimization - Multiprocessing Mode")
    print(f"{'='*70}")
    print(f"Total instances: {total_instances}")
    print(f"Number of workers: {n_workers}")
    print(f"CPUs available: {cpu_count()}")
    print(f"Random seed: {args.seed}")
    print(f"{'='*70}\n")

    # Prepare arguments for parallel processing
    tasks = [
        (i, no_cities, no_airports, args.seed, args.verbose, total_instances)
        for i, (no_cities, no_airports) in enumerate(inputs)
    ]

    start_time = time.time()

    # Process in parallel with progress bar
    results = []
    with Pool(processes=n_workers) as pool:
        if args.no_progress:
            # Without progress bar
            for result in pool.imap(process_single_instance, tasks):
                results.append(result)
        else:
            # With progress bar
            try:
                for result in tqdm(pool.imap(process_single_instance, tasks),
                                  total=total_instances,
                                  desc="Processing instances",
                                  unit="instance"):
                    results.append(result)
            except ImportError:
                # Fallback if tqdm is not installed
                print("Note: Install tqdm for progress bar (pip install tqdm)\n")
                for i, result in enumerate(pool.imap(process_single_instance, tasks)):
                    results.append(result)
                    if (i + 1) % 50 == 0 or (i + 1) == total_instances:
                        print(f"Completed: {i+1}/{total_instances} instances")

    elapsed = time.time() - start_time

    print(f"\n{'='*70}")
    print(f"All {total_instances} instances completed in {elapsed:.2f} seconds")
    print(f"Average time per instance: {elapsed/total_instances:.2f} seconds")
    print(f"{'='*70}\n")

    # Extract results
    GA_performances = [r['ga_performance'] for r in results]
    SA_performances = [r['sa_performance'] for r in results]
    GA_convergence_histories = [r['ga_convergence'] for r in results]
    SA_convergence_histories = [r['sa_convergence'] for r in results]

    # Calculate statistics
    GA_array = np.array(GA_performances)
    GA_accuracy_mean = np.mean(GA_array[:,1])
    GA_accuracy_std = np.std(GA_array[:,1])
    GA_time_mean = np.mean(GA_array[:,3])
    GA_time_std = np.std(GA_array[:,3])

    SA_array = np.array(SA_performances)
    SA_accuracy_mean = np.mean(SA_array[:,1])
    SA_accuracy_std = np.std(SA_array[:,1])
    SA_time_mean = np.mean(SA_array[:,3])
    SA_time_std = np.std(SA_array[:,3])

    # Print results
    print("="*70)
    print("RESULTS")
    print("="*70)
    print("\n=== Genetic Algorithm ===")
    print(f"Accuracy: mean = {GA_accuracy_mean:.4f}, std = {GA_accuracy_std:.4f}")
    print(f"Normalized time: mean = {GA_time_mean:.6e}, std = {GA_time_std:.6e}")

    print("\n=== Simulated Annealing ===")
    print(f"Accuracy: mean = {SA_accuracy_mean:.4f}, std = {SA_accuracy_std:.4f}")
    print(f"Normalized time: mean = {SA_time_mean:.6e}, std = {SA_time_std:.6e}")
    print("="*70)

    # Save results
    print("\nSaving results...")

    with open(RESULT_DIR+"GA_performances.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Best Distance", "Accuracy", "Time (s)", "Normalized Time"])
        writer.writerows(GA_performances)

    with open(RESULT_DIR+"SA_performances.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Best Distance", "Accuracy", "Time (s)", "Normalized Time"])
        writer.writerows(SA_performances)

    with open(RESULT_DIR+"summary_statistics.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Algorithm", "Accuracy Mean", "Accuracy Std", "Normalized Time Mean", "Normalized Time Std"])
        writer.writerow(["Genetic Algorithm", GA_accuracy_mean, GA_accuracy_std, GA_time_mean, GA_time_std])
        writer.writerow(["Simulated Annealing", SA_accuracy_mean, SA_accuracy_std, SA_time_mean, SA_time_std])

    # Save convergence histories
    with open(RESULT_DIR+"GA_convergence_histories.pkl", "wb") as f:
        pickle.dump(GA_convergence_histories, f)

    with open(RESULT_DIR+"SA_convergence_histories.pkl", "wb") as f:
        pickle.dump(SA_convergence_histories, f)

    print(f"\nResults saved to {RESULT_DIR}")
    print(f"  - GA_performances.csv ({len(GA_performances)} instances)")
    print(f"  - SA_performances.csv ({len(SA_performances)} instances)")
    print(f"  - summary_statistics.csv")
    print(f"  - GA_convergence_histories.pkl")
    print(f"  - SA_convergence_histories.pkl")
    print("\n✓ All done!")

if __name__ == "__main__":
    main()
