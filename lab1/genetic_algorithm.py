import random

from individual import Individual
from schwefel import schwefel


class GeneticAlgorithm:

    def __init__(self, seed = None):
        if seed is not None:
            random.seed(seed)
        self.population_size = 30
        self.dimension = 5
        self.min_value = -500
        self.max_value = 500
        self.tournament_size = 3
        self.crossover_probability = 0.9
        self.mutation_probability = 0.1
        self.mutation_sigma = 65

    def create_individual(self):
        genes = []
        for _ in range (self.dimension):
            value = random.uniform(self.min_value,self.max_value)
            genes.append(value)
        return Individual(genes)

    def create_population(self):
        population = []
        for _ in range(self.population_size):
            population.append(self.create_individual())

        return population

    def evaluate_population(self, population):

        for individual in population:
            individual.fitness = schwefel(individual.genes)

    def get_best_individual(self, population):
        best = population[0]
        for individual in population:
            if individual.fitness < best.fitness:
                best = individual
        return best



    def tournament_selection(self, population):

        candidates = random.sample(population, self.tournament_size)

        best = candidates[0]

        for individual in candidates:
            if individual.fitness < best.fitness:
                best = individual
        return best


    def crossover(self, parent1, parent2):
        if random.random() > self.crossover_probability:
            return Individual(parent1.genes.copy()), Individual(parent2.genes.copy())
        alpha = random.random()

        child1_genes = []
        child2_genes = []

        for i in range(self.dimension):
            gene1 = alpha*parent1.genes[i] + (1-alpha)*parent2.genes[i]
            gene2 = (1 - alpha) * parent1.genes[i] + alpha * parent2.genes[i]

            child1_genes.append(gene1)
            child2_genes.append(gene2)

        return Individual(child1_genes), Individual(child2_genes)

    def mutate(self, individual):
        for i in range(self.dimension):
            if random.random() <  self.mutation_probability:
                change = random.gauss(0,self.mutation_sigma)
                individual.genes[i] += change
                individual.genes[i] = max(self.min_value, min(self.max_value, individual.genes[i]))


    def create_new_generation(self, population):
        new_population = []

        elite = self.get_best_individual(population)
        new_population.append(Individual(elite.genes.copy(), elite.fitness))

        while len(new_population) < self.population_size:
            parent1 = self.tournament_selection(population)
            parent2 = self.tournament_selection(population)
            child1, child2 = self.crossover(parent1, parent2)

            self.mutate(child1)
            self.mutate(child2)
            new_population.append(child1)

            if len(new_population) < self.population_size:
                new_population.append(child2)

        return new_population


    def run(self, generations=300):
        population = self.create_population()
        self.evaluate_population(population)

        history = []
        best = self.get_best_individual(population)
        history.append(best.fitness)

        for generation in range(generations):
            population = self.create_new_generation(population)
            self.evaluate_population(population)

            best = self.get_best_individual(population)
            history.append(best.fitness)

        return best, history


