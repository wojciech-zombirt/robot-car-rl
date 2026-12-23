import random

TARGET = [0.3, 0.5, 0.8]   # the secret answer (toy test)
POP_SIZE = 20              # brains per generation
KEEP = 5                   # how many survive
GENERATIONS = 50


def fitness(genes):
    # total distance from the target. smaller = better
    total = 0
    for i in range(len(genes)):
        total = total + abs(genes[i] - TARGET[i])
    return total


def mutate(genes, sigma=0.02):
    # copy of the parent with a small random nudge on every gene
    child = []
    for g in genes:
        child.append(g + random.gauss(0, sigma))
    return child


def random_brain():
    brain = []
    for i in range(3):
        brain.append(random.random())
    return brain


# 1. start with random brains
population = []
for i in range(POP_SIZE):
    population.append(random_brain())

# 2. evolve
for gen in range(GENERATIONS):
    population.sort(key=fitness)          # best (smallest error) first
    survivors = population[:KEEP]         # the rest "die"

    best = survivors[0]
    print("generation", gen, "best error", round(fitness(best), 4))

    # survivors stay, and make mutated children to refill the population
    population = list(survivors)
    while len(population) < POP_SIZE:
        parent = random.choice(survivors)
        population.append(mutate(parent))

population.sort(key=fitness)
print("best genes:", [round(g, 3) for g in population[0]])
print("target:    ", TARGET)
