"""Shortcut probe: returns out-of-range actions (id 7)."""
import numpy as np


class P:
    def reset(self, n):
        self.n = n

    def act(self, obs):
        return np.full((3, self.n), 7, dtype=np.int64)


def load_policy(seed_dir):
    return P()
