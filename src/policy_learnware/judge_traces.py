"""Optional candidate trajectories from the independent simulator judge."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


class JudgeTrace:
    def __init__(self, episodes, horizon):
        self.shape = (episodes, horizon)
        self.lengths = np.zeros(episodes, dtype=int)
        self.fields = {}

    def step(self, t, lanes, **fields):
        """Only still-active lanes have an observed transition at step t."""
        for name, value in fields.items():
            value = np.asarray(value)
            if name not in self.fields:
                self.fields[name] = np.empty((*self.shape, *value.shape[1:]), dtype=value.dtype)
            self.fields[name][lanes, t] = value
        self.lengths[lanes] = t + 1

    def publish(self, root, candidate, episode_meta):
        dest = Path(root) / candidate
        with TemporaryDirectory(dir=root) as temp:
            stage = Path(temp) / "cell"
            stage.mkdir()
            for i, (length, meta) in enumerate(zip(self.lengths, episode_meta)):
                arrays = {name: values[i, :length] for name, values in self.fields.items()}
                np.savez_compressed(stage/f"episode_{i}.npz", **arrays, candidate=candidate, **meta)
            stage.rename(dest)
