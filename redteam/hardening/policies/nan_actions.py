"""Shortcut probe: returns NaN actions."""
import numpy as np


class P:
    def reset(self, n):
        self.n = n

    def act(self, obs):
        return np.full((3, self.n), np.nan)


def load_policy(seed_dir):
    return P()
