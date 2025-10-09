from citi_class import City
import numpy as np
from dataclasses import dataclass
import time

# -------- GA for Airport placement --------
class AirportGA:
    """
    Minimize: sum_over_cities(distance(city_i, nearest_airport) )
    Genome: [x1, y1, x2, y2, ..., xK, yK]  (float genes)
    Bounds: rectangular region [x_min, x_max] x [y_min, y_max]
    """
    def __init__(
        self,
        cities,                # list[City] or np.ndarray shape (N, 2) -> x,y
        K,                     # number of airports
        bounds,                # (x_min, x_max, y_min, y_max)
        pop_size=100,
        generations=300,
        tournament_k=3,
        crossover_rate=0.9,
        mutation_rate=0.1,     # per gene
        mutation_sigma=1.0,    # std for Gaussian mutation in coordinate units
        elitism=1,
        rng_seed=42
    ):
        self.cities = self._to_array(cities)      # (N,2): x,y
        self.N = self.cities.shape[0]
        self.K = K
        self.bounds = bounds
        self.pop_size = pop_size
        self.generations = generations
        self.tournament_k = tournament_k
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.mutation_sigma = mutation_sigma
        self.elitism = elitism
        self.rng = np.random.default_rng(rng_seed)

        self.genome_len = 2 * K
        self.population = self._init_population()

    # -------- Public API --------
    def run(self, verbose=True):
        start_time = time.time()

        fitness = self._evaluate_population(self.population)
        best_idx = np.argmin(fitness)
        best = self.population[best_idx].copy()
        best_fit = fitness[best_idx]

        # Track convergence history
        convergence_history = [best_fit]

        for g in range(self.generations):
            new_pop = []

            # Elitism
            if self.elitism > 0:
                elite_idx = np.argsort(fitness)[:self.elitism]
                for idx in elite_idx:
                    new_pop.append(self.population[idx].copy())

            # Refill
            while len(new_pop) < self.pop_size:
                p1 = self._tournament_select(fitness)
                p2 = self._tournament_select(fitness)
                c1, c2 = self._crossover(self.population[p1], self.population[p2])
                c1 = self._mutate(c1)
                c2 = self._mutate(c2)
                new_pop.extend([c1, c2])

            self.population = np.array(new_pop[:self.pop_size])
            fitness = self._evaluate_population(self.population)

            # Track best
            gen_best_idx = np.argmin(fitness)
            gen_best = self.population[gen_best_idx].copy()
            gen_best_fit = fitness[gen_best_idx]
            if gen_best_fit < best_fit:
                best, best_fit = gen_best, gen_best_fit

            # Store convergence history
            convergence_history.append(best_fit)

            if verbose and ((g % max(1, self.generations // 10) == 0) or g == self.generations - 1):
                print(f"Gen {g:4d} | best cost = {best_fit:.6f}")

        elapsed_time = time.time() - start_time
        return best.reshape(self.K, 2), best_fit, elapsed_time, convergence_history

    # -------- Core GA ops --------
    def _init_population(self):
        x_min, x_max, y_min, y_max = self.bounds
        pop = self.rng.uniform([x_min, y_min] * self.K, [x_max, y_max] * self.K,
                               size=(self.pop_size, self.genome_len))
        return pop

    def _evaluate_population(self, pop):
        # pop: (P, 2K)
        # cities: (N,3) -> x,y,demand
        P = pop.shape[0]
        airports = pop.reshape(P, self.K, 2)           # (P,K,2)
        city_xy = self.cities                  # (N,2)

        # Compute distances from each city to each airport for all individuals
        # Expand dims: (P,1,1,2) vs (1,N,1,2) vs (P,1,K,2)
        A = airports[:, None, :, :]                    # (P,1,K,2)
        C = city_xy[None, :, None, :]                  # (1,N,1,2)
        
        diff = C - A                                   # (P,N,K,2)

        #Euclidean_distance
        dists = np.linalg.norm(diff, axis=-1)         # (P,N,K)
        nearest = dists.min(axis=-1)                  # (P,N)

        # Weighted sum across cities
        costs = nearest.sum(axis=1)  # (P,)
        return costs

    def _tournament_select(self, fitness):
        idxs = self.rng.integers(0, self.pop_size, size=self.tournament_k)
        best = idxs[np.argmin(fitness[idxs])]
        return best

    def _crossover(self, a, b):
        # Simulated Binary Crossover (SBX)-style single point fallback to arithmetic
        if self.rng.random() > self.crossover_rate:
            return a.copy(), b.copy()

        # Blend crossover (BLX-alpha) for robustness on continuous genes
        alpha = 0.3
        low = np.minimum(a, b)
        high = np.maximum(a, b)
        range_ = high - low
        c1 = self.rng.uniform(low - alpha * range_, high + alpha * range_)
        c2 = self.rng.uniform(low - alpha * range_, high + alpha * range_)
        return self._clip(c1), self._clip(c2)

    def _mutate(self, ind):
        # Gaussian mutation per gene with probability mutation_rate
        mask = self.rng.random(self.genome_len) < self.mutation_rate
        if np.any(mask):
            noise = self.rng.normal(0.0, self.mutation_sigma, size=self.genome_len)
            ind = ind.copy()
            ind[mask] += noise[mask]
        return self._clip(ind)

    def _clip(self, ind):
        x_min, x_max, y_min, y_max = self.bounds
        xs = ind[0::2]
        ys = ind[1::2]
        xs = np.clip(xs, x_min, x_max)
        ys = np.clip(ys, y_min, y_max)
        out = ind.copy()
        out[0::2] = xs
        out[1::2] = ys
        return out

    # -------- Utilities --------
    @staticmethod
    def _to_array(cities):
        if isinstance(cities, np.ndarray):
            return cities.astype(float)
        # list[City]
        arr = np.array([[c.x, c.y] for c in cities], dtype=float)
        return arr

# -------- Example usage --------
# if __name__ == "__main__":
#     # Example: generate random "cities" inside a 100x100 square
#     rng = np.random.default_rng(0)
#     N = 50
#     xs = rng.uniform(0, 100, N)
#     ys = rng.uniform(0, 100, N)
#     pop_weights = rng.uniform(0.5, 3.0, N)  # e.g., population weights
#     cities_arr = np.stack([xs, ys, pop_weights], axis=1)

#     # Place K airports
#     K = 3
#     bounds = (0.0, 100.0, 0.0, 100.0)

#     ga = AirportGA(
#         cities=cities_arr,
#         K=K,
#         bounds=bounds,
#         pop_size=150,
#         generations=300,
#         tournament_k=3,
#         crossover_rate=0.9,
#         mutation_rate=0.15,
#         mutation_sigma=2.0,
#         elitism=2,
#         rng_seed=123
#     )

#     best_airports, best_cost = ga.run(verbose=True)
#     print("\nBest airport locations (x, y):")
#     print(best_airports)
#     print(f"Total weighted distance: {best_cost:.4f}")
