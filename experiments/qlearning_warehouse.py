"""Robot trong kho hàng 8x8: Q-learning và SARSA.

Trạng thái là vị trí; hành động là lên, xuống, trái, phải. Mỗi bước hợp lệ -1, đâm kệ hoặc biên -5 (đứng yên),
đến đích +50. Hai môi trường: xác định, và trơn trượt (10% số bước bị thay bằng hành động ngẫu nhiên).
So sánh với chính sách ngẫu nhiên và đường ngắn nhất do BFS tìm được.

Chạy: python -m experiments.qlearning_warehouse   ->  experiments/results/qlearning.json
"""
import json
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

N, START, GOAL = 8, (0, 0), (7, 1)
WALLS = {(3, 0), (3, 1), (3, 2), (3, 3), (3, 4), (3, 5), (5, 2), (5, 3), (5, 4), (5, 5), (5, 6), (5, 7), (1, 3)}
ACTIONS = [(-1, 0), (1, 0), (0, -1), (0, 1)]
EPISODES, MAX_STEPS, ALPHA, GAMMA = 4000, 120, 0.15, 0.95
EPS_START, EPS_DECAY, EPS_MIN = 1.0, 0.998, 0.03
SEEDS = (11, 23, 42, 57, 91)
OUT = Path(__file__).resolve().parent / "results" / "qlearning.json"


def is_free(cell):
    return 0 <= cell[0] < N and 0 <= cell[1] < N and cell not in WALLS


def index(cell):
    return cell[0] * N + cell[1]


class Warehouse:
    def __init__(self, slip, rng):
        self.slip, self.rng = slip, rng

    def reset(self):
        self.cell = START
        return START

    def step(self, action):
        if self.slip and self.rng.random() < self.slip:
            action = int(self.rng.integers(4))
        target = self.cell[0] + ACTIONS[action][0], self.cell[1] + ACTIONS[action][1]
        if not is_free(target):
            return self.cell, -5.0, False
        self.cell = target
        return (target, 50.0, True) if target == GOAL else (target, -1.0, False)


def choose(Q, cell, eps, rng):
    if rng.random() < eps:
        return int(rng.integers(4))
    q = Q[index(cell)]
    return int(rng.choice(np.flatnonzero(q == q.max())))


def train(algorithm, seed, slip):
    rng = np.random.default_rng(seed)
    env = Warehouse(slip, np.random.default_rng(seed + 1000))
    Q, eps = np.zeros((N * N, 4)), EPS_START
    for _ in range(EPISODES):
        s = env.reset()
        a = choose(Q, s, eps, rng)
        for _ in range(MAX_STEPS):
            s2, r, done = env.step(a)
            a2 = choose(Q, s2, eps, rng)
            future = Q[index(s2)].max() if algorithm == "Q-learning" else Q[index(s2), a2]
            Q[index(s), a] += ALPHA * ((r if done else r + GAMMA * future) - Q[index(s), a])
            s, a = s2, a2
            if done:
                break
        eps = max(EPS_MIN, eps * EPS_DECAY)
    return Q


def evaluate(policy, slip, seed, episodes=100):
    rng, env = np.random.default_rng(seed), Warehouse(slip, np.random.default_rng(seed + 7))
    steps, rewards = [], []
    for _ in range(episodes):
        s, total = env.reset(), 0.0
        for t in range(1, MAX_STEPS + 1):
            s, r, done = env.step(policy(s, rng))
            total += r
            if done:
                steps.append(t)
                break
        rewards.append(total)
    return 100 * len(steps) / episodes, float(np.mean(steps)), float(np.mean(rewards))


def shortest_path():
    distance, queue = {START: 0}, deque([START])
    while queue:
        cell = queue.popleft()
        for dr, dc in ACTIONS:
            nxt = cell[0] + dr, cell[1] + dc
            if is_free(nxt) and nxt not in distance:
                distance[nxt] = distance[cell] + 1
                queue.append(nxt)
    return distance[GOAL]


def job(args):
    algorithm, seed, slip = args
    Q = train(algorithm, seed, slip)
    return evaluate(lambda s, rng: int(np.argmax(Q[index(s)])), slip, seed + 5), float(Q[index(START)].max())


def main():
    n = shortest_path()
    out = {"bfs_steps": n, "discounted_return_by_hand": 50 * GAMMA ** (n - 1) - sum(GAMMA ** i for i in range(n - 1)), "results": {}}
    jobs = [(a, s, p) for p in (0.0, 0.1) for a in ("Q-learning", "SARSA") for s in SEEDS]
    with ProcessPoolExecutor(4) as pool:
        done = dict(zip(jobs, pool.map(job, jobs)))
    for slip, name in ((0.0, "xác định"), (0.1, "trượt 10%")):
        success, steps, reward = evaluate(lambda s, rng: int(rng.integers(4)), slip, 999, episodes=1000)
        out["results"][f"{name}, ngẫu nhiên"] = {"success_%": round(success, 1), "steps": round(steps, 1), "reward": round(reward, 1)}
        for algorithm in ("Q-learning", "SARSA"):
            runs = np.array([done[algorithm, s, slip][0] for s in SEEDS])
            mean, sd = runs.mean(0).round(2), runs.std(0, ddof=1).round(2)
            out["results"][f"{name}, {algorithm}"] = {k: [float(m), float(d)] for k, m, d in zip(("success_%", "steps", "reward"), mean, sd)}
    out["q_start_learned"] = done["Q-learning", 42, 0.0][1]
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
