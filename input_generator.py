import numpy as np
import csv

N_min = 1000
N_max = 10000

n_min = 3
n_max = 10

SEED = 42
np.random.seed(SEED)

def generate_n_cities(inputs):
    cities = np.random.randint(N_min,N_max,inputs)
    airports = np.random.randint(n_min,n_max,inputs)
    return np.stack([cities,airports],1)

def export_cities_to_csv(inputs, filename="inputs.csv"):
    with open(filename, "w", newline="") as f:
        writer = csv.writer(f)
        # write header
        writer.writerow(["cities", "airport"])
        # write data rows
        writer.writerows(inputs)

inputs = generate_n_cities(1000)
export_cities_to_csv(inputs=inputs)