"""Device-independent interface to the exported DOPE stochastic SAC actor."""
import numpy as np


class DopePolicy:
    def __init__(self, path, seed=0):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        self.actor = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        self.action_dim = next(node.shape[-1] for node in self.actor.get_inputs() if node.name == "noise")
        self.rng = np.random.default_rng(seed)

    def sample(self, observations, rng):
        observations = np.asarray(observations, dtype=np.float32)
        batch = np.atleast_2d(observations)
        noise = rng.standard_normal((len(batch), self.action_dim)).astype(np.float32)
        actions, = self.actor.run(["action"], {"observations": batch, "noise": noise})
        return actions[0] if observations.ndim == 1 else actions

    def __call__(self, observations):
        return self.sample(observations, self.rng)
