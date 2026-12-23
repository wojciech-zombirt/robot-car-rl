"""make_video.py - GIF of a random brain vs the evolved brain. Also: python make_video.py --live opens a window."""
import math
import sys

import cv2
import numpy as np

import soccer_env as S
from evolve_soccer import N_GENES, brain_action
from soccer_env import SoccerEnv

SC = 160


def draw(env, label, goals, game):
    h, w = int(S.ARENA_H * SC) + 40, int(S.ARENA_W * SC) + 40
    img = np.full((h, w, 3), 245, np.uint8)
    p = lambda x, y: (int(20 + x * SC), int(20 + (S.ARENA_H - y) * SC))
    cv2.rectangle(img, p(0, S.ARENA_H), p(S.ARENA_W, 0), (80, 80, 80), 2)
    cv2.line(img, p(S.ARENA_W, S.ARENA_H / 2 + S.GOAL_HALF), p(S.ARENA_W, S.ARENA_H / 2 - S.GOAL_HALF), (0, 160, 0), 8)
    c = env.car
    for sgn in (-1, 1):
        a = c[2] + sgn * S.CAMERA_HALF_FOV
        cv2.line(img, p(c[0], c[1]), p(c[0] + 0.7 * math.cos(a), c[1] + 0.7 * math.sin(a)), (200, 200, 200), 1)
    cv2.circle(img, p(c[0], c[1]), int(S.CAR_R * SC), (200, 120, 0), -1)
    cv2.line(img, p(c[0], c[1]), p(c[0] + 0.2 * math.cos(c[2]), c[1] + 0.2 * math.sin(c[2])), (0, 0, 0), 3)
    cv2.circle(img, p(*env.ball), max(int(S.BALL_R * SC), 5), (0, 100, 230), -1)
    cv2.putText(img, f"{label}   game {game}   goals {goals}", (10, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    return img


def episodes(genes, label, seeds, frame_skip=2):
    frames, goals = [], 0
    for n, seed in enumerate(seeds, 1):
        env = SoccerEnv(seed=seed)
        obs, _ = env.reset(seed=seed)
        done, t = False, 0
        while not done:
            obs, r, term, trunc, info = env.step(brain_action(genes, obs))
            done = term or trunc
            if t % frame_skip == 0 or done:
                frames.append(draw(env, label, goals + int(info["scored"] and done), n))
            t += 1
        goals += int(info["scored"])
        frames.extend([frames[-1]] * 4)
    return frames


if __name__ == "__main__":
    best = np.load("best_brain.npy")
    rng = np.random.default_rng(0)
    random_brain = rng.uniform(-1, 1, N_GENES)
    seeds = [201, 202, 203, 204]
    frames = episodes(random_brain, "BEFORE: random brain", seeds) + episodes(best, "AFTER: evolved brain", seeds)
    if "--live" in sys.argv:
        for f in frames:
            cv2.imshow("evolution (q = quit)", f)
            if cv2.waitKey(60) & 0xFF == ord("q"):
                break
        cv2.destroyAllWindows()
    else:
        from PIL import Image
        imgs = [Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)) for f in frames]
        imgs[0].save("evolution.gif", save_all=True, append_images=imgs[1:], duration=60, loop=0)
        print("saved evolution.gif,", len(imgs), "frames")
