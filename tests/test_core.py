import unittest
import numpy as np

from environments import ContextualBandit, TaskSpec, feature_dim, features
from agents import ReflectiveStrategyEvolution, EvolutionAgent


class CoreTests(unittest.TestCase):
    def test_feature_shape_and_action_specificity(self):
        context = np.linspace(-1, 1, 8)
        phi = features(context, 2)
        self.assertEqual(phi.shape, (feature_dim(),))
        self.assertEqual(phi[0], 1.0)
        self.assertEqual(phi[1 + 2], 1.0)
        self.assertFalse(np.array_equal(phi, features(context, 3)))

    def test_rewards_are_bounded(self):
        for task in ("linear", "nonlinear", "sparse", "nonstationary"):
            env = ContextualBandit(TaskSpec(task), seed=7)
            context = np.zeros(8)
            rewards = env.expected_rewards(context, 0)
            self.assertEqual(rewards.shape, (6,))
            self.assertTrue(np.all(rewards >= 0.0))
            self.assertTrue(np.all(rewards <= 1.0))

    def test_nonstationary_shift_changes_oracle(self):
        env = ContextualBandit(TaskSpec("nonstationary", shift_at=10), seed=3)
        context = np.ones(8)
        before = env.expected_rewards(context, 0)
        after = env.expected_rewards(context, 10)
        self.assertFalse(np.allclose(before, after))

    def test_population_agents_return_valid_actions(self):
        env = ContextualBandit(TaskSpec("linear"), seed=1)
        context = np.zeros(8)
        for cls in (EvolutionAgent, ReflectiveStrategyEvolution):
            agent = cls(seed=2)
            action, reward = agent.step(context, env, 0)
            self.assertIn(action, range(6))
            self.assertGreaterEqual(reward, 0.0)
            self.assertLessEqual(reward, 1.0)
            self.assertGreaterEqual(agent.queries, 1)


if __name__ == "__main__":
    unittest.main()
