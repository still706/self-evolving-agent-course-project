"""Run the full benchmark and write machine-readable results.

Example:
    python src/run_experiments.py --seeds 10 --rounds 1000 --output results
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Dict, List

import numpy as np

from agents import make_agent
from environments import ContextualBandit, TaskSpec, TASK_NAMES


AGENTS = ("Random", "UCB", "Linear-eps", "EvolutionOnly", "RSE-onlineOnly", "RSE-noOnline", "RSE-noRepair", "RSE")


class ScheduledEnvironment:
    """Use common random numbers across agents for a fair comparison."""

    def __init__(self, base: ContextualBandit, noises: np.ndarray):
        self.base = base
        self.noises = noises

    def expected_rewards(self, context, round_index):
        return self.base.expected_rewards(context, round_index)

    def reward(self, context, action, round_index, _agent_noise):
        return self.base.reward(context, action, round_index, float(self.noises[round_index]))


def run_one(task_name: str, agent_name: str, seed: int, rounds: int) -> Dict:
    spec = TaskSpec(name=task_name, rounds=rounds, shift_at=rounds // 2)
    env = ContextualBandit(spec, seed=seed)
    data_rng = np.random.default_rng(10_000 + seed)
    contexts = data_rng.uniform(-1.0, 1.0, size=(rounds, env.w.shape[1]))
    noises = data_rng.uniform(0.0, 1.0, size=rounds)
    scheduled = ScheduledEnvironment(env, noises)
    agent = make_agent(agent_name, seed=seed)

    rewards = np.zeros(rounds)
    regrets = np.zeros(rounds)
    for t in range(rounds):
        context = contexts[t]
        action, reward = agent.step(context, scheduled, t)
        oracle = env.oracle_action(context, t)
        best = float(env.expected_rewards(context, t)[oracle])
        rewards[t] = reward
        regrets[t] = best - reward

    tail = min(200, rounds)
    shift = rounds // 2
    adaptation_window = min(100, rounds - shift)
    result = {
        "task": task_name,
        "agent": agent_name,
        "seed": seed,
        "rounds": rounds,
        "mean_reward": float(np.mean(rewards)),
        "tail_reward": float(np.mean(rewards[-tail:])),
        "regret": float(np.sum(regrets)),
        "queries": int(agent.queries),
        "reward_per_1k_queries": float(np.sum(rewards) / max(1, agent.queries) * 1000.0),
    }
    if task_name == "nonstationary":
        result["pre_shift_reward"] = float(np.mean(rewards[shift - adaptation_window:shift]))
        result["post_shift_reward"] = float(np.mean(rewards[shift:shift + adaptation_window]))
        result["adaptation_drop"] = result["pre_shift_reward"] - result["post_shift_reward"]
    return result


def aggregate(rows: List[Dict]) -> List[Dict]:
    grouped = {}
    for row in rows:
        grouped.setdefault((row["task"], row["agent"]), []).append(row)
    summary = []
    metric_keys = [
        "mean_reward", "tail_reward", "regret", "queries",
        "reward_per_1k_queries", "pre_shift_reward",
        "post_shift_reward", "adaptation_drop",
    ]
    for (task, agent), items in sorted(grouped.items()):
        out = {"task": task, "agent": agent, "n": len(items)}
        for key in metric_keys:
            if key not in items[0]:
                continue
            values = np.array([x[key] for x in items], dtype=float)
            out[key] = float(np.mean(values))
            out[key + "_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
        summary.append(out)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--rounds", type=int, default=1000)
    parser.add_argument("--output", default="results")
    args = parser.parse_args()

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for task in TASK_NAMES:
        for agent in AGENTS:
            task_rows = []
            for seed in range(args.seeds):
                row = run_one(task, agent, seed, args.rounds)
                rows.append(row)
                task_rows.append(row)
            mean_reward = np.mean([r["mean_reward"] for r in task_rows])
            print(f"{task:14s} {agent:14s} mean_reward={mean_reward:.4f}", flush=True)

    raw_fields = []
    for row in rows:
        for key in row:
            if key not in raw_fields:
                raw_fields.append(key)
    with (output / "raw.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=raw_fields)
        writer.writeheader()
        writer.writerows(rows)

    summary = aggregate(rows)
    summary_fields = []
    for row in summary:
        for key in row:
            if key not in summary_fields:
                summary_fields.append(key)
    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=summary_fields)
        writer.writeheader()
        writer.writerows(summary)

    metadata = {
        "seeds": args.seeds,
        "rounds": args.rounds,
        "tasks": list(TASK_NAMES),
        "agents": list(AGENTS),
        "common_random_numbers": True,
        "python": sys.version.split()[0],
        "numpy": np.__version__,
    }
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Wrote {len(rows)} raw runs to {output}")


if __name__ == "__main__":
    main()
