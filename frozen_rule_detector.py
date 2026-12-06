"""Batch the rule arithmetic for the frozen experiment's UnimNeuron adapter."""

import numpy as np

from creditcard_feasibility import RuleDetector


class FrozenRuleDetector(RuleDetector):
    """Keep the original learner and evaluate its per-rule arithmetic in NumPy."""

    def _compute_rule_activations_and_dists(self, x):
        x = np.asarray(x, dtype=float).ravel()
        if not self.rules:
            return np.zeros(0), np.zeros(0)
        centers = np.stack([rule.center for rule in self.rules])
        weights = np.stack([rule.w for rule in self.rules])
        # Match the scalar denominator in gaussian_membership, including its floor.
        denominators = np.array([2.0 * float(max(rule.sigma, 1e-6)) ** 2 for rule in self.rules])
        offsets = x - centers
        memberships = np.exp(-(offsets ** 2) / denominators[:, None])
        inputs = weights * memberships + (1.0 - weights) * self.e
        low = inputs.min(axis=1)
        high = inputs.max(axis=1)
        activations = np.select(
            [(high <= self.e) & (low < self.e), (low >= self.e) & (high > self.e)],
            [low, high],
            default=inputs.mean(axis=1),
        )
        return activations, np.abs(offsets).max(axis=1)
