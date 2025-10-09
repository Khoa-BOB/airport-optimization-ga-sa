from citi_class import City
from dataclasses import dataclass
import numpy as np
import math
import time

# -------- Simulated Annealing for Airport placement --------
class AirportSA:
    """
    Objective:
      Minimize sum_i (city_i, nearest_airport)

    Representation (solution vector):
      [x1, y1, x2, y2, ..., xK, yK]  (length = 2K)

    bounds: (x_min, x_max, y_min, y_max)
    """
    def __init__(
        self,
        cities,                    # list[City] or np.ndarray(N,2)
        K,                         # number of airports
        bounds,                    # (x_min, x_max, y_min, y_max)
        initial_temp=1_000.0,
        stop_temp=1e-3,
        cooling_rate=0.995,        # T <- T * cooling_rate per step
        step_size=2.0,             # std dev for Gaussian perturbation (coordinate units)
        max_iter=5000,
        rng_seed=42,
        verbose=True,
    ):
        self.cities = self._to_array(cities)      # (N,2): x,y
        self.K = int(K)
        self.bounds = bounds
        self.T = float(initial_temp)
        self.T_min = float(stop_temp)
        self.cooling = float(cooling_rate)
        self.step = float(step_size)
        self.max_iter = int(max_iter)
        self.verbose = verbose
        self.rng = np.random.default_rng(rng_seed)

        self.dim = 2 * self.K
        self.current = self._random_solution()
        self.current_cost = self._cost(self.current)
        self.best = self.current.copy()
        self.best_cost = float(self.current_cost)

    # ---------- Public API ----------
    def run(self):
        start_time = time.time()

        # Track convergence history
        convergence_history = [self.best_cost]

        it = 0
        no_improvement = 0
        while self.T > self.T_min and it < self.max_iter:
            candidate = self._neighbor(self.current)
            cand_cost = self._cost(candidate)
            delta = cand_cost - self.current_cost

            # Accept if better, else with Boltzmann probability
            if delta <= 0 or self.rng.random() < math.exp(-delta / self.T):
                self.current, self.current_cost = candidate, cand_cost
                if cand_cost < self.best_cost:
                    self.best, self.best_cost = candidate.copy(), cand_cost
                    no_improvement = 0
                else:
                    no_improvement += 1
            else:
                no_improvement += 1

            # Cool down
            self.T *= self.cooling
            it += 1

            # Store convergence history
            convergence_history.append(self.best_cost)

            if self.verbose and (it % max(1, self.max_iter // 10) == 0 or it == self.max_iter):
                print(f"Iter {it:6d} | T={self.T:.4f} | best={self.best_cost:.6f} | stagnant={no_improvement}")

        elapsed_time = time.time() - start_time
        return self.best.reshape(self.K, 2), self.best_cost, elapsed_time, convergence_history

    # ---------- Core mechanics ----------
    def _random_solution(self):
        x_min, x_max, y_min, y_max = self.bounds
        sol = self.rng.uniform([x_min, y_min] * self.K, [x_max, y_max] * self.K)
        return sol

    def _neighbor(self, sol):
        """Gaussian perturbation of a random airport coordinate (or a few)."""
        cand = sol.copy()
        # choose 1–3 genes to shake (adaptive randomness)
        nshake = self.rng.integers(1, min(3, self.dim) + 1)
        idxs = self.rng.choice(self.dim, size=nshake, replace=False)
        noise = self.rng.normal(0.0, self.step, size=nshake)
        cand[idxs] += noise
        return self._clip(cand)

    def _cost(self, sol):
        airports = sol.reshape(self.K, 2)              # (K,2)
        city_xy = self.cities                  # (N,2)
        
        # distances from each city to each airport -> (N,K)
        dists = np.linalg.norm(city_xy[:, None, :] - airports[None, :, :], axis=-1)
        nearest = np.min(dists, axis=1)                # (N,)
        return float(np.sum(nearest))

    def _clip(self, sol):
        x_min, x_max, y_min, y_max = self.bounds
        sol = sol.copy()
        sol[0::2] = np.clip(sol[0::2], x_min, x_max)   # x coords
        sol[1::2] = np.clip(sol[1::2], y_min, y_max)   # y coords
        return sol

    @staticmethod
    def _to_array(cities):
        if isinstance(cities, np.ndarray):
            return cities.astype(float)
        return np.array([[c.x, c.y] for c in cities], dtype=float)

# ---------- Example usage ----------
# if __name__ == "__main__":
#     rng = np.random.default_rng(0)
#     N = 60
#     cities = [City(float(x), float(y), float(w))
#               for x, y, w in zip(rng.uniform(0, 100, N),
#                                  rng.uniform(0, 100, N),
#                                  rng.uniform(0.5, 3.0, N))]
#     bounds = (0.0, 100.0, 0.0, 100.0)
#     K = 3

#     sa = AirportSA(
#         cities=cities, K=K, bounds=bounds,
#         initial_temp=1500.0, stop_temp=1e-3,
#         cooling_rate=0.996, step_size=2.5,
#         max_iter=60_000, rng_seed=123, verbose=True
#     )
#     best_airports, best_cost = sa.run()
#     print("\nBest airport locations (x, y):")
#     print(best_airports)
#     print(f"Total weighted distance: {best_cost:.4f}")
