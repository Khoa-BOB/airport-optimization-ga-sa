import numpy as np
import csv

SEED = 42
np.random.seed(SEED)

def generate_n_cities(N, x_min= 0, x_max= 100, y_min = 0, y_max=100):
    xs = np.random.uniform(x_min, x_max, N)
    ys = np.random.uniform(y_min,y_max,N)
    return np.stack([xs,ys],1)

def export_cities_to_csv(cities, filename="cities.csv"):
    with open(filename, "w", newline="") as f:
        writer = csv.writer(f)
        # write header
        writer.writerow(["x", "y"])
        # write data rows
        writer.writerows(cities)


# Sample usage
# cities = generate_n_cities(10)
# export_cities_to_csv(cities=cities)
