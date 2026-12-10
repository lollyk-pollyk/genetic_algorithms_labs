import random

from schwefel import schwefel
from individual import Individual

class RandomSearch:
    def __init__(self, seed = None):
        if seed is not None:
            random.seed(seed)
        self.dimension = 5
        self.min_value = -500
        self.max_value = 500

    def create_individuaal(self):
        genes = []
        for _ in range(self.dimension):
            value = random.uniform(self.min_value, self.max_value)
            genes.append(value)

        return Individual(genes)

    def run(self, evaluations = 9030):
        best_individual = None
        for _ in range(evaluations):
            individual = self.create_individuaal()
            individual.fitness = schwefel(individual.genes)

            if best_individual is None:
                best_individual = individual

            elif individual.fitness < best_individual.fitness:
                best_individual = individual
        return best_individual

