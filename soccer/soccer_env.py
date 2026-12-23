"""soccer_env.py - 2D soccer simulation for the LAFVIN car.

The car only "sees" what the real camera could see (bearing + size of ball and goal),
so a brain trained here can later be fed from YOLO + a coloured goal marker.
Actions copy your real commands: 0 = F (forward pulse), 1 = L, 2 = R.
"""
import math

import gymnasium as gym
import numpy as np
from gymnasium import spaces

# ---------- CALIBRATE THESE ON THE REAL CAR (see README_SIM.md) ----------
ARENA_W, ARENA_H = 4.0, 3.0      # metres, your floor area
GOAL_HALF = 0.40                 # half width of goal opening on the right wall (m)
FWD_STEP = 0.10                  # metres moved by one F pulse (0.4 s)
TURN_STEP = math.radians(15)     # degrees turned by one L/R pulse (0.25 s)
CAMERA_HALF_FOV = math.radians(32)
CAR_R, BALL_R = 0.10, 0.04
BALL_PUSH = 1.3                  # ball speed relative to car step when pushed
BALL_FRICTION = 0.55             # velocity kept each step
# ---------- randomisation (makes the brain robust on the real car) ----------
STEP_NOISE = 0.20                # +-20 % on every move
OBS_NOISE = 0.03                 # camera offset noise
DETECT_DROP = 0.05               # chance YOLO misses the ball in a frame
MAX_STEPS = 300


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class SoccerEnv(gym.Env):
    metadata = {"render_modes": ["human"]}

    def __init__(self, seed=None):
        super().__init__()
        self.action_space = spaces.Discrete(3)
        # [ball_vis, ball_off, ball_size, goal_vis, goal_off, goal_size, last_ball_off, a0, a1, a2]
        self.observation_space = spaces.Box(-1.0, 1.0, shape=(10,), dtype=np.float32)
        self.rng = np.random.default_rng(seed)
        self.goal = np.array([ARENA_W, ARENA_H / 2])

    # ---------------- helpers ----------------
    def _bearing(self, target):
        d = target - self.car[:2]
        return wrap(math.atan2(d[1], d[0]) - self.car[2]), float(np.hypot(*d))

    def _see(self, target, drop=0.0, size_scale=0.25):
        b, dist = self._bearing(target)
        if abs(b) > CAMERA_HALF_FOV or self.rng.random() < drop:
            return 0.0, 0.0, 0.0
        # same convention as track.py: -1 = left edge of picture, +1 = right edge
        off = np.clip(-b / CAMERA_HALF_FOV + self.rng.normal(0, OBS_NOISE), -1, 1)
        size = float(np.clip(size_scale / max(dist, 0.05), 0, 1))
        return 1.0, float(off), size

    def _obs(self):
        bv, bo, bs = self._see(self.ball, DETECT_DROP, 0.12)
        gv, go, gs = self._see(self.goal, 0.0, 0.5)
        if bv:
            self.last_ball_off = bo
        a = np.zeros(3)
        a[self.last_action] = 1.0
        return np.array([bv, bo, bs, gv, go, gs, self.last_ball_off, *a], dtype=np.float32)

    # ---------------- gym API ----------------
    def reset(self, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        r = self.rng
        self.car = np.array([r.uniform(0.3, 2.0), r.uniform(0.4, ARENA_H - 0.4), r.uniform(-math.pi, math.pi)])
        while True:
            self.ball = np.array([r.uniform(1.0, ARENA_W - 0.6), r.uniform(0.5, ARENA_H - 0.5)])
            if np.hypot(*(self.ball - self.car[:2])) > 0.5:
                break
        self.ball_v = np.zeros(2)
        self.t = 0
        self.last_action = 0
        self.last_ball_off = 0.0
        self.prev_ball_goal = float(np.hypot(*(self.goal - self.ball)))
        self.prev_car_ball = float(np.hypot(*(self.ball - self.car[:2])))
        return self._obs(), {}

    def step(self, action):
        self.t += 1
        self.last_action = int(action)
        reward = -0.01
        k = 1 + self.rng.uniform(-STEP_NOISE, STEP_NOISE)
        if action == 0:
            move = FWD_STEP * k
            self.car[0] += move * math.cos(self.car[2])
            self.car[1] += move * math.sin(self.car[2])
        elif action == 1:
            self.car[2] = wrap(self.car[2] + TURN_STEP * k)
        else:
            self.car[2] = wrap(self.car[2] - TURN_STEP * k)

        # car walls
        hit = False
        for i, lim in enumerate((ARENA_W, ARENA_H)):
            if self.car[i] < CAR_R or self.car[i] > lim - CAR_R:
                self.car[i] = float(np.clip(self.car[i], CAR_R, lim - CAR_R))
                hit = True
        if hit:
            reward -= 0.05

        # push ball
        d = self.ball - self.car[:2]
        dist = float(np.hypot(*d))
        if dist < CAR_R + BALL_R and action == 0:
            heading = np.array([math.cos(self.car[2]), math.sin(self.car[2])])
            self.ball_v = heading * FWD_STEP * BALL_PUSH
        if dist < CAR_R + BALL_R:  # no overlap
            n = d / max(dist, 1e-6)
            self.ball = self.car[:2] + n * (CAR_R + BALL_R)
        self.ball = self.ball + self.ball_v
        self.ball_v = self.ball_v * BALL_FRICTION

        # ball walls / goal
        scored = False
        if self.ball[0] >= ARENA_W:
            if abs(self.ball[1] - ARENA_H / 2) < GOAL_HALF:
                scored = True
            else:
                self.ball[0] = ARENA_W - BALL_R
                self.ball_v[0] *= -0.5
        if self.ball[0] < BALL_R:
            self.ball[0], self.ball_v[0] = BALL_R, abs(self.ball_v[0]) * 0.5
        for i in (1,):
            if self.ball[i] < BALL_R:
                self.ball[i], self.ball_v[i] = BALL_R, abs(self.ball_v[i]) * 0.5
            elif self.ball[i] > ARENA_H - BALL_R:
                self.ball[i], self.ball_v[i] = ARENA_H - BALL_R, -abs(self.ball_v[i]) * 0.5

        # shaping rewards
        bg = float(np.hypot(*(self.goal - self.ball)))
        cb = float(np.hypot(*(self.ball - self.car[:2])))
        reward += 8.0 * (self.prev_ball_goal - bg)          # ball moving toward goal
        if self.prev_ball_goal - bg < 0.01:                 # ball not moving toward goal:
            reward += 1.0 * (self.prev_car_ball - cb)       # at least get closer to it
        self.prev_ball_goal, self.prev_car_ball = bg, cb
        if scored:
            reward += 20.0

        terminated = scored
        truncated = self.t >= MAX_STEPS
        return self._obs(), float(reward), terminated, truncated, {"scored": scored}
