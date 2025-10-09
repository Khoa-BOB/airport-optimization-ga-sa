import csv
import numpy as np
import city_generator
from genetic_algorithm import AirportGA
from simulated_annealing import AirportSA

RESULT_DIR = './Results/'

def load_inputs(filename="inputs.csv"):
    inputs = np.genfromtxt(filename, delimiter=",", skip_header=1)
    return inputs

def main():
    inputs = load_inputs()
    GA_performances = []
    GA_convergence_histories = []

    SA_performances = []
    SA_convergence_histories = []


    for no_cities, no_airports in inputs:
        N = int(no_cities)
        n = int(no_airports)

        cities = city_generator.generate_n_cities(N)

        # Perfrom Genetic Algorithm
        airport_GA = AirportGA(cities=cities, K=n, bounds=(0.0, 100.0, 0.0, 100.0))
        _, best_distance_GA, timelapse_GA, convergence_GA = airport_GA.run()

        # Calculate accuracy and normalized time for GA
        accuracy_GA = best_distance_GA / (N*n)
        normalized_time_GA = timelapse_GA / (N*n)
        GA_performances.append((best_distance_GA, accuracy_GA, timelapse_GA, normalized_time_GA))
        GA_convergence_histories.append(convergence_GA)


        # Perform Simulated Annealing
        airport_SA = AirportSA(cities=cities, K=n, bounds=(0.0, 100.0, 0.0, 100.0))
        _, best_distance_SA, timelapse_SA, convergence_SA = airport_SA.run()


        # Calculate accuracy and normalized time for SA
        accuracy_SA = best_distance_SA / (N*n)
        normalized_time_SA = timelapse_SA / (N*n)
        SA_performances.append((best_distance_SA, accuracy_SA, timelapse_SA, normalized_time_SA))
        SA_convergence_histories.append(convergence_SA)


    # Calculate statistic
    # Genetic Algorithm
    GA_array = np.array(GA_performances)
    GA_accuracy_mean = np.mean(GA_array[:,1])
    GA_accuracy_std = np.std(GA_array[:,1])

    GA_time_mean = np.mean(GA_array[:,3])
    GA_time_std = np.std(GA_array[:,3])

    # Simulated Algorithm
    SA_array = np.array(SA_performances)
    SA_accuracy_mean = np.mean(SA_array[:,1])
    SA_accuracy_std = np.std(SA_array[:,1])

    SA_time_mean = np.mean(SA_array[:,3])
    SA_time_std = np.std(SA_array[:,3])

    # Print results
    print("\n=== Genetic Algorithm ===")
    print(f"Accuracy: mean = {GA_accuracy_mean:.4f}, std = {GA_accuracy_std:.4f}")
    print(f"Normalized time: mean = {GA_time_mean:.6e}, std = {GA_time_std:.6e}")

    print("\n=== Simulated Annealing ===")
    print(f"Accuracy: mean = {SA_accuracy_mean:.4f}, std = {SA_accuracy_std:.4f}")
    print(f"Normalized time: mean = {SA_time_mean:.6e}, std = {SA_time_std:.6e}")

    # Write to CSV
    with open(RESULT_DIR+"GA_performances.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Best Distance", "Accuracy", "Time (s)", "Normalized Time"])  # header row
        writer.writerows(GA_performances)

    with open(RESULT_DIR+"SA_performances.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Best Distance", "Accuracy", "Time (s)", "Normalized Time"])  # header row
        writer.writerows(SA_performances)

    # Write summary statistics to CSV
    with open(RESULT_DIR+"summary_statistics.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Algorithm", "Accuracy Mean", "Accuracy Std", "Normalized Time Mean", "Normalized Time Std"])
        writer.writerow(["Genetic Algorithm", GA_accuracy_mean, GA_accuracy_std, GA_time_mean, GA_time_std])
        writer.writerow(["Simulated Annealing", SA_accuracy_mean, SA_accuracy_std, SA_time_mean, SA_time_std])

    # Save convergence histories
    import pickle
    with open(RESULT_DIR+"GA_convergence_histories.pkl", "wb") as f:
        pickle.dump(GA_convergence_histories, f)

    with open(RESULT_DIR+"SA_convergence_histories.pkl", "wb") as f:
        pickle.dump(SA_convergence_histories, f)

    print(f"\nSaved {len(GA_convergence_histories)} GA convergence histories")
    print(f"Saved {len(SA_convergence_histories)} SA convergence histories")






if __name__ == "__main__":
    main()

