"""evolve_soccer.py - evolve a soccer brain with pygad (no PyTorch needed).

The brain is a tiny neural network made of plain numbers (genes).
pygad does the sorting, breeding and mutating. Fitness = how well it plays in soccer_env.
"""
import sys

import numpy as np
import pygad

from soccer_env import SoccerEnv

N_IN, N_HID, N_OUT = 10, 8, 3
N_GENES = N_IN * N_HID + N_HID + N_HID * N_OUT + N_OUT   # 115 numbers
SEEDS = [1, 2, 3, 4, 5, 6]                                # the "exam" games every brain plays


def brain_action(genes, obs):
    g = np.asarray(genes)
    i = 0
    w1 = g[i:i + N_IN * N_HID].reshape(N_IN, N_HID); i += N_IN * N_HID
    b1 = g[i:i + N_HID]; i += N_HID
    w2 = g[i:i + N_HID * N_OUT].reshape(N_HID, N_OUT); i += N_HID * N_OUT
    b2 = g[i:i + N_OUT]
    hidden = np.tanh(obs @ w1 + b1)
    return int(np.argmax(hidden @ w2 + b2))


def play(genes, seed):
    env = SoccerEnv(seed=seed)
    obs, _ = env.reset(seed=seed)
    total, done = 0.0, False
    while not done:
        obs, r, term, trunc, info = env.step(brain_action(genes, obs))
        total += r
        done = term or trunc
    return total, info["scored"]


def fitness_func(ga, genes, idx):
    return sum(play(genes, s)[0] for s in SEEDS) / len(SEEDS)


if __name__ == "__main__":
    generations = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    history = []

    def on_generation(ga):
        best = ga.best_solution()[1]
        history.append(best)
        print(f"generation {ga.generations_completed:3d}  best fitness {best:7.2f}", flush=True)

    ga = pygad.GA(
        num_generations=generations,
        num_parents_mating=10,
        sol_per_pop=40,
        num_genes=N_GENES,
        fitness_func=fitness_func,
        init_range_low=-1.0,
        init_range_high=1.0,
        parent_selection_type="tournament",
        keep_parents=5,
        crossover_type="uniform",
        mutation_type="random",
        mutation_percent_genes=10,
        random_mutation_min_val=-0.3,
        random_mutation_max_val=0.3,
        on_generation=on_generation,
    )
    ga.run()
    best, fit, _ = ga.best_solution()
    np.save("best_brain.npy", best)
    goals = sum(play(best, 100 + s)[1] for s in range(20))
    print(f"saved best_brain.npy | fitness {fit:.2f} | goals in 20 NEW games: {goals}")
    np.save("history.npy", np.array(history))
