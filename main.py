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
    SA_performances = []

    for no_cities, no_airports in inputs:
        cities = city_generator.generate_n_cities(int(no_cities))

        # Perfrom Genetic Algorithm
        airport_GA = AirportGA(cities=cities, K=int(no_airports), bounds=(0.0, 100.0, 0.0, 100.0))
        _, best_distance_GA, timelapse_GA = airport_GA.run()
        GA_performances.append((best_distance_GA,timelapse_GA))

        # Perform Simulated Annealing
        airport_SA = AirportSA(cities=cities, K=int(no_airports), bounds=(0.0, 100.0, 0.0, 100.0))
        _, best_distance_SA, timelapse_SA = airport_SA.run()
        SA_performances.append((best_distance_SA,timelapse_SA))

        # Write to CSV
        with open(RESULT_DIR+"GA_performances.csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["Best Distance", "Time (s)"])  # header row
            writer.writerows(GA_performances)

        with open(RESULT_DIR+"SA_performances.csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["Best Distance", "Time (s)"])  # header row
            writer.writerows(GA_performances)


if __name__ == "__main__":
    main()

