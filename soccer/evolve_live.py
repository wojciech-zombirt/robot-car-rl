"""evolve_live.py - watch evolution happen LIVE.

After every generation, the best brain so far plays one game in the window.
Press q in the window to stop. The best brain is saved to best_brain.npy.

    python evolve_live.py            # opens the window
    python evolve_live.py --no-window 3   # headless test, 3 generations
"""
import sys

import cv2
import numpy as np
import pygad

from evolve_soccer import N_GENES, brain_action, fitness_func
from make_video import draw
from soccer_env import SoccerEnv

HEADLESS = "--no-window" in sys.argv
args = [a for a in sys.argv[1:] if not a.startswith("--")]
GENERATIONS = int(args[0]) if args else 80
history = []
stop = {"q": False}


def graph(width, height=70):
    img = np.full((height, width, 3), 255, np.uint8)
    if len(history) > 1:
        lo, hi = min(history), max(history)
        span = max(hi - lo, 1e-6)
        pts = [(int(10 + i * (width - 20) / max(GENERATIONS - 1, 1)),
                int(height - 10 - (v - lo) / span * (height - 20))) for i, v in enumerate(history)]
        cv2.polylines(img, [np.array(pts)], False, (0, 130, 0), 2)
    cv2.putText(img, "fitness over generations", (10, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (60, 60, 60), 1)
    return img


def show_game(genes, gen, fit):
    env = SoccerEnv(seed=int(np.random.randint(1_000_000)))
    obs, _ = env.reset()
    done, goals, t = False, 0, 0
    while not done:
        obs, r, term, trunc, info = env.step(brain_action(genes, obs))
        done = term or trunc
        if HEADLESS:
            continue
        if t % 2 == 0 or done:
            frame = draw(env, f"generation {gen}  fitness {fit:.1f}", int(info["scored"] and done), 1)
            cv2.imshow("evolution LIVE (q = quit)", np.vstack([frame, graph(frame.shape[1])]))
            if cv2.waitKey(25) & 0xFF == ord("q"):
                stop["q"] = True
                return
        t += 1
    if not HEADLESS:
        cv2.waitKey(300)


def on_generation(ga):
    best, fit, _ = ga.best_solution()
    history.append(fit)
    print(f"generation {ga.generations_completed:3d}  best fitness {fit:7.2f}", flush=True)
    show_game(best, ga.generations_completed, fit)
    if stop["q"]:
        return "stop"


ga = pygad.GA(
    num_generations=GENERATIONS, num_parents_mating=10, sol_per_pop=40, num_genes=N_GENES,
    fitness_func=fitness_func, init_range_low=-1.0, init_range_high=1.0,
    parent_selection_type="tournament", keep_elitism=2, crossover_type="uniform",
    mutation_type="random", mutation_percent_genes=10,
    random_mutation_min_val=-0.3, random_mutation_max_val=0.3, on_generation=on_generation,
)
ga.run()
best, fit, _ = ga.best_solution()
np.save("best_brain.npy", best)
print(f"saved best_brain.npy (fitness {fit:.2f})")
cv2.destroyAllWindows()
