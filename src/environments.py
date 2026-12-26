"""Synthetic contextual-bandit benchmarks for the reflective evolution agent.

The environments are deliberately small and deterministic so that every result in
the report can be reproduced without an API key or a large dataset.  They still
contain the four difficulties relevant to an adaptive agent: partial feedback,
nonlinear rewards, sparse rewards and non-stationarity.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import List

import numpy as np


TASK_NAMES = ("linear", "nonlinear", "sparse", "nonstationary")
N_ACTIONS = 6
N_CONTEXT = 8


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


@dataclass
class TaskSpec:
    name: str
    rounds: int = 1000
    noise_std: float = 0.08
    shift_at: int = 500


class ContextualBandit:
    """A contextual bandit with known feature semantics but hidden reward laws."""

    def __init__(self, spec: TaskSpec, seed: int):
        self.spec = spec
        self.rng = np.random.default_rng(seed)
        self.w = self.rng.normal(0.0, 1.0, size=(N_ACTIONS, N_CONTEXT))
        self.v = self.rng.normal(0.0, 1.0, size=(N_ACTIONS, N_CONTEXT))
        self.bias = self.rng.normal(0.0, 0.35, size=N_ACTIONS)
        if spec.name == "nonstationary":
            # A second, unrelated reward law becomes active halfway through.
            self.w2 = self.rng.normal(0.0, 1.0, size=(N_ACTIONS, N_CONTEXT))
            self.v2 = self.rng.normal(0.0, 1.0, size=(N_ACTIONS, N_CONTEXT))
            self.bias2 = self.rng.normal(0.0, 0.35, size=N_ACTIONS)

    def _parameters(self, round_index: int):
        if self.spec.name == "nonstationary" and round_index >= self.spec.shift_at:
            return self.w2, self.v2, self.bias2
        return self.w, self.v, self.bias

    def expected_rewards(self, context: np.ndarray, round_index: int) -> np.ndarray:
        w, v, bias = self._parameters(round_index)
        linear = context @ w.T + bias
        if self.spec.name == "nonlinear":
            score = 1.35 * linear + 0.75 * np.sin(1.7 * (context @ v.T))
            return _sigmoid(score)
        if self.spec.name == "sparse":
            # Sparse but learnable: only actions in the upper tail pay out.
            raw = 1.1 * linear
            return (raw > 0.9).astype(float)
        return _sigmoid(1.7 * linear)

    def reward(self, context: np.ndarray, action: int, round_index: int, noise: float) -> float:
        mean = float(self.expected_rewards(context, round_index)[action])
        if self.spec.name == "sparse":
            # Bernoulli sparse reward; the caller supplies common random numbers.
            return 1.0 if noise < mean else 0.0
        observed = mean + (2.0 * noise - 1.0) * self.spec.noise_std
        return float(np.clip(observed, 0.0, 1.0))

    def oracle_action(self, context: np.ndarray, round_index: int) -> int:
        return int(np.argmax(self.expected_rewards(context, round_index)))


def features(context: np.ndarray, action: int) -> np.ndarray:
    """Linear policy features: bias + action + context/action interactions."""
    context = np.asarray(context, dtype=float)
    one_hot = np.zeros(N_ACTIONS, dtype=float)
    one_hot[action] = 1.0
    interaction = (context[:, None] * one_hot[None, :]).ravel()
    return np.concatenate(([1.0], one_hot, interaction))


def feature_dim() -> int:
    return 1 + N_ACTIONS + N_CONTEXT * N_ACTIONS
