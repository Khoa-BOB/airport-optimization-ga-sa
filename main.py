import csv
import numpy as np
import city_generator
from genetic_algorithm import AirportGA
from simulated_annealing import AirportSA

def load_inputs(filename="inputs.csv"):
    inputs = np.genfromtxt(filename, delimiter=",", skip_header=1)
    return inputs

def main():
    inputs = load_inputs()
    for no_cities, no_airports in inputs:
        cities = city_generator.generate_n_cities(int(no_cities))

        # Perfrom Genetic Algorithm
        airport_GA = AirportGA(cities=cities, K=int(no_airports), bounds=(0.0, 100.0, 0.0, 100.0))
        print(airport_GA.run())

        # Perform Simulated Annealing
        airport_SA = AirportSA(cities=cities, K=int(no_airports), bounds=(0.0, 100.0, 0.0, 100.0))
        print(airport_SA.run())

        break
   
if __name__ == "__main__":
    main()

