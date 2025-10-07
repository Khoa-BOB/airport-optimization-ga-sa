import csv
import numpy as np
import city_generator
import genetic_algoritm
import simulated_annealing

def load_inputs(filename="inputs.csv"):
    inputs = np.genfromtxt(filename, delimiter=",", skip_header=1)
    return inputs

def main():
    inputs = load_inputs()
    for ip in inputs:
        cities = city_generator.generate_n_cities(int(ip[0]))

        # Perfrom Genetic Algorithm

        # Perform Simulated Annealing
        
   
if __name__ == "__main__":
    main()

