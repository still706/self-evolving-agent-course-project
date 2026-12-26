"""Agents used in the benchmark.

ReflectiveStrategyEvolution (RSE) is the proposed method.  It combines a
population of linear policies with reward-centred online updates, an elite
archive, and a failure-contrastive repair operator.  EvolutionOnly removes the
reflective operators and is the most important ablation.
"""
from __future__ import annotations

from collections import deque
from typing import Deque, List, Tuple
import math

import numpy as np

from environments import N_ACTIONS, feature_dim, features


class BaseAgent:
    name = "base"

    def __init__(self, seed: int):
        self.rng = np.random.default_rng(seed)
        self.queries = 0

    def step(self, context: np.ndarray, env, round_index: int) -> Tuple[int, float]:
        raise NotImplementedError


class RandomAgent(BaseAgent):
    name = "Random"

    def step(self, context, env, round_index):
        action = int(self.rng.integers(N_ACTIONS))
        reward = env.reward(context, action, round_index, float(self.rng.random()))
        self.queries += 1
        return action, reward


class UCBAgent(BaseAgent):
    name = "UCB"

    def __init__(self, seed: int):
        super().__init__(seed)
        self.counts = np.zeros(N_ACTIONS)
        self.values = np.zeros(N_ACTIONS)

    def step(self, context, env, round_index):
        t = self.queries + 1
        if np.any(self.counts == 0):
            action = int(np.argmin(self.counts))
        else:
            bonus = np.sqrt(2.0 * math.log(t) / self.counts)
            action = int(np.argmax(self.values + bonus))
        reward = env.reward(context, action, round_index, float(self.rng.random()))
        self.counts[action] += 1
        self.values[action] += (reward - self.values[action]) / self.counts[action]
        self.queries += 1
        return action, reward


class LinearAgent(BaseAgent):
    name = "Linear-eps"

    def __init__(self, seed: int, learning_rate: float = 0.08, epsilon: float = 0.10):
        super().__init__(seed)
        self.w = np.zeros(feature_dim())
        self.learning_rate = learning_rate
        self.epsilon = epsilon

    def _scores(self, context):
        return np.array([self.w @ features(context, a) for a in range(N_ACTIONS)])

    def step(self, context, env, round_index):
        scores = self._scores(context)
        if self.rng.random() < self.epsilon:
            action = int(self.rng.integers(N_ACTIONS))
        else:
            action = int(np.argmax(scores))
        reward = env.reward(context, action, round_index, float(self.rng.random()))
        phi = features(context, action)
        # A single-sample reward-centred policy-gradient update.
        baseline = float(np.mean(scores)) * 0.0 + 0.5
        self.w += self.learning_rate * (reward - baseline) * phi
        self.queries += 1
        return action, reward


class EvolutionAgent(BaseAgent):
    """Population evolution without reflective updates or replay."""

    name = "EvolutionOnly"
    population_size = 16
    generation_size = 20

    def __init__(self, seed: int):
        super().__init__(seed)
        self.population = self.rng.normal(0.0, 0.05, size=(self.population_size, feature_dim()))
        self.fitness = np.zeros(self.population_size)
        self.generation = 0
        self.elite = 0

    def _scores(self, context, weights):
        return np.array([weights @ features(context, a) for a in range(N_ACTIONS)])

    def _choose(self, context, weights, epsilon=0.05):
        if self.rng.random() < epsilon:
            return int(self.rng.integers(N_ACTIONS))
        return int(np.argmax(self._scores(context, weights)))

    def _evolve(self):
        order = np.argsort(self.fitness)[::-1]
        n_elite = max(2, self.population_size // 4)
        elites = self.population[order[:n_elite]].copy()
        children = []
        while len(children) < self.population_size:
            p1, p2 = self.rng.choice(n_elite, size=2, replace=False)
            mask = self.rng.random(feature_dim()) < 0.5
            child = np.where(mask, elites[p1], elites[p2])
            child += self.rng.normal(0.0, 0.06, size=feature_dim())
            children.append(child)
        # Keep one untouched elite and a small random immigrant pool.
        children[0] = elites[0]
        children[-1] = self.rng.normal(0.0, 0.05, size=feature_dim())
        self.population = np.asarray(children)
        self.fitness.fill(0.0)
        self.elite = 0
        self.generation += 1

    def step(self, context, env, round_index):
        eval_action = self._choose(context, self.population[self.elite], epsilon=0.0)
        eval_reward = env.reward(context, eval_action, round_index, float(self.rng.random()))
        self.queries += 1

        for i, weights in enumerate(self.population):
            action = self._choose(context, weights)
            reward = env.reward(context, action, round_index, float(self.rng.random()))
            self.fitness[i] += reward
            self.queries += 1

        self.elite = int(np.argmax(self.fitness))
        if (round_index + 1) % self.generation_size == 0:
            self._evolve()
        return eval_action, eval_reward


class ReflectiveStrategyEvolution(EvolutionAgent):
    """Proposed algorithm: evolution + online repair + elite replay."""

    name = "RSE"
    population_size = 16
    generation_size = 20

    def __init__(
        self,
        seed: int,
        learning_rate: float = 0.06,
        repair_rate: float = 0.12,
        use_repair: bool = True,
        use_online: bool = True,
        use_replay: bool = True,
    ):
        super().__init__(seed)
        self.learning_rate = learning_rate
        self.repair_rate = repair_rate
        self.use_repair = use_repair
        self.use_online = use_online
        self.use_replay = use_replay
        self.archive: Deque[Tuple[float, np.ndarray, int]] = deque(maxlen=64)
        self.replay_batch = 12

    def _remember(self, reward: float, context: np.ndarray, action: int):
        if not self.use_replay:
            return
        item = (reward, context.copy(), action)
        self.archive.append(item)
        # Keep a high-quality but non-identical memory.
        if len(self.archive) == self.archive.maxlen:
            values = np.array([x[0] for x in self.archive])
            worst = int(np.argmin(values))
            if reward > values[worst]:
                self.archive[worst] = item

    def _online_update(self, weights, context, action, reward, baseline):
        phi = features(context, action)
        weights += self.learning_rate * (reward - baseline) * phi

    def _reflective_repair(self, weights):
        if not self.archive:
            return
        memory = list(self.archive)
        if len(memory) > self.replay_batch:
            idx = self.rng.choice(len(memory), size=self.replay_batch, replace=False)
            memory = [memory[i] for i in idx]
        for best_reward, context, best_action in memory:
            scores = self._scores(context, weights)
            current = int(np.argmax(scores))
            if current != best_action:
                # Failure-contrastive mutation: move mass from the action the
                # current policy prefers to the action that actually paid off.
                delta = features(context, best_action) - features(context, current)
                weights += self.repair_rate * delta

    def _evolve(self):
        order = np.argsort(self.fitness)[::-1]
        n_elite = max(3, self.population_size // 4)
        elites = self.population[order[:n_elite]].copy()
        children = []
        while len(children) < self.population_size:
            p1, p2 = self.rng.choice(n_elite, size=2, replace=False)
            mask = self.rng.random(feature_dim()) < 0.5
            child = np.where(mask, elites[p1], elites[p2])
            child += self.rng.normal(0.0, 0.05, size=feature_dim())
            children.append(child)
        children[0] = elites[0]
        children[-1] = self.rng.normal(0.0, 0.05, size=feature_dim())
        # Repair the weaker half using remembered successes.  This is the key
        # difference from EvolutionOnly.
        if self.use_repair:
            for child in children[self.population_size // 2:]:
                self._reflective_repair(child)
        self.population = np.asarray(children)
        self.fitness.fill(0.0)
        self.elite = 0
        self.generation += 1

    def step(self, context, env, round_index):
        eval_action = self._choose(context, self.population[self.elite], epsilon=0.0)
        eval_reward = env.reward(context, eval_action, round_index, float(self.rng.random()))
        self.queries += 1
        self._remember(eval_reward, context, eval_action)

        batch_rewards = []
        batch_actions = []
        for i, weights in enumerate(self.population):
            action = self._choose(context, weights)
            reward = env.reward(context, action, round_index, float(self.rng.random()))
            self.fitness[i] += reward
            batch_rewards.append(reward)
            batch_actions.append(action)
            self._remember(reward, context, action)
            self.queries += 1

        baseline = float(np.mean(batch_rewards))
        if self.use_online:
            for i, weights in enumerate(self.population):
                action = batch_actions[i]
                reward = batch_rewards[i]
                self._online_update(weights, context, action, reward, baseline)

        self.elite = int(np.argmax(self.fitness))
        if (round_index + 1) % self.generation_size == 0:
            self._evolve()
        return eval_action, eval_reward


class RSENoRepair(ReflectiveStrategyEvolution):
    name = "RSE-noRepair"

    def __init__(self, seed: int):
        super().__init__(seed, use_repair=False)


class RSEOnlineOnly(ReflectiveStrategyEvolution):
    name = "RSE-onlineOnly"

    def __init__(self, seed: int):
        super().__init__(seed, use_repair=False, use_replay=False)


class RSENoOnline(ReflectiveStrategyEvolution):
    name = "RSE-noOnline"

    def __init__(self, seed: int):
        super().__init__(seed, use_online=False)


def make_agent(name: str, seed: int):
    if name == "Random":
        return RandomAgent(seed)
    if name == "UCB":
        return UCBAgent(seed)
    if name == "Linear-eps":
        return LinearAgent(seed)
    if name == "EvolutionOnly":
        return EvolutionAgent(seed)
    if name == "RSE":
        return ReflectiveStrategyEvolution(seed)
    if name == "RSE-noRepair":
        return RSENoRepair(seed)
    if name == "RSE-onlineOnly":
        return RSEOnlineOnly(seed)
    if name == "RSE-noOnline":
        return RSENoOnline(seed)
    raise ValueError(f"Unknown agent: {name}")
