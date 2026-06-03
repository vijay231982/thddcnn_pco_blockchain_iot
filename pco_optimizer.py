import random
import numpy as np

class PineConeOptimizer:
    '''
    Pine Cone Optimization-inspired hyperparameter search.
    This is a practical research implementation using seed dispersal,
    exploration, exploitation, and best-cone retention.
    '''

    def __init__(self, search_space, population_size=6, iterations=3, seed=42):
        self.search_space = search_space
        self.population_size = population_size
        self.iterations = iterations
        random.seed(seed)
        np.random.seed(seed)

    def sample_candidate(self):
        candidate = {}
        for key, values in self.search_space.items():
            candidate[key] = random.choice(values)
        return candidate

    def mutate_candidate(self, candidate):
        mutated = candidate.copy()
        key = random.choice(list(self.search_space.keys()))
        mutated[key] = random.choice(self.search_space[key])
        return mutated

    def optimize(self, objective_fn):
        population = [self.sample_candidate() for _ in range(self.population_size)]
        best_candidate = None
        best_score = -float("inf")
        history = []

        for iteration in range(self.iterations):
            scored = []

            for candidate in population:
                score = objective_fn(candidate)
                scored.append((score, candidate))
                if score > best_score:
                    best_score = score
                    best_candidate = candidate

            scored.sort(reverse=True, key=lambda x: x[0])
            elites = [c for _, c in scored[: max(1, self.population_size // 2)]]

            new_population = elites.copy()
            while len(new_population) < self.population_size:
                parent = random.choice(elites)
                child = self.mutate_candidate(parent)
                new_population.append(child)

            population = new_population
            history.append({
                "iteration": iteration + 1,
                "best_score": best_score,
                "best_candidate": best_candidate
            })

        return best_candidate, best_score, history
