"""Frozen policies always receive raw observations."""
import numpy as np

from . import ringtrack, walker


class BoundedLaplace:
    """Independent Laplace coordinates centred on a frozen action, truncated to [-1, 1]."""

    def __init__(self, actor, scale, seed):
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("positive finite action scale required")
        self.actor = actor
        self.scale = scale
        self.rng = np.random.default_rng(seed)

    def _parts(self, obs):
        loc = np.asarray(self.actor(obs), dtype=np.float64)
        if np.any(np.abs(loc) > 1):
            raise ValueError("bounded policy expects centres in [-1,1]")
        left = -np.expm1(-(1 + loc) / self.scale)
        right = -np.expm1(-(1 - loc) / self.scale)
        return loc, left, left + right

    def _log_density(self, actions, loc, mass):
        a = np.asarray(actions)
        terms = -np.abs(a - loc) / self.scale - np.log(self.scale * mass)
        return np.where(np.any(np.abs(a) > 1, axis=-1), -np.inf, terms.sum(axis=-1))

    def log_prob(self, obs, actions):
        loc, _, mass = self._parts(obs)
        return self._log_density(actions, loc, mass)

    def _draw(self, loc, left, mass, rng):
        # Separate generators keep each judge episode invariant to batching.
        if isinstance(rng, (list, tuple)):
            u = np.stack([r.random(loc.shape[-1]) for r in rng])
        else:
            u = rng.random(loc.shape)
        offset = u * mass - left
        magnitude = np.minimum(np.abs(offset), np.nextafter(1., 0.))
        return (loc - np.sign(offset) * self.scale * np.log1p(-magnitude)).astype(np.float32)

    def sample_with_log_prob(self, obs, rng):
        loc, left, mass = self._parts(obs)
        actions = self._draw(loc, left, mass, rng)
        return actions, self._log_density(actions, loc, mass)

    def sample(self, obs, rng):
        return self._draw(*self._parts(obs), rng)

    def __call__(self, obs):
        return self.sample(obs, self.rng)



def load_policy(spec, seed=0):
    if spec["kind"] == "dope_onnx":
        from .dope import DopePolicy
        return DopePolicy(spec["path"], seed, spec.get("action_mode", "google"))
    if spec["kind"] == "bounded_laplace":
        return BoundedLaplace(load_policy(spec["base"], seed), spec["scale"], seed)
    if spec["kind"] == "ring":
        return ringtrack.policy(spec)
    if spec["kind"] == "walker_bc":
        return walker.load_policy(spec)
    if spec["kind"] == "frozen_torch":
        import numpy as np
        import torch
        actor = torch.jit.load(spec["path"], map_location="cpu").eval()

        @torch.inference_mode()
        def act(obs):
            x = np.asarray(obs, dtype=np.float32)
            actions = actor(torch.tensor(np.atleast_2d(x))).numpy()
            return actions[0] if x.ndim == 1 else actions
        return act
    if spec["kind"] == "brax_checkpoint" and spec["algorithm"] == "sac":
        import jax
        import numpy as np
        from brax.training import checkpoint as common_checkpoint
        from brax.training.agents.sac import checkpoint, networks

        config = checkpoint.load_config(spec["path"])
        network = common_checkpoint.get_network(config, networks.make_sac_networks)
        policy = networks.make_inference_fn(network)(checkpoint.load(spec["path"]), deterministic=True)
        key = jax.random.PRNGKey(0)
        action = jax.jit(lambda observations: policy(observations, key)[0])

        def act(obs):
            x = np.asarray(obs, dtype=np.float32)
            actions = np.asarray(action(np.atleast_2d(x)))
            return actions[0] if x.ndim == 1 else actions
        return act
    if spec["kind"] == "am10_bundle":
        from .am10 import load_policy as load_bundle
        return load_bundle(spec, seed=seed)
    raise ValueError(f"Unknown policy kind {spec['kind']}")
