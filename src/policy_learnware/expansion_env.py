"""Batched MuJoCo Playground tasks with the archived source reset distributions."""
from functools import lru_cache

import numpy as np

FISH_BODY_SCALE = {"s0": 1., "s1": .75}


def source_bounds(task, source):
    if task == "FishSwim":
        return None  # Both dynamics use the full native reset distribution.
    if task == "CartpoleSwingup":
        # Native reset angle = pi + N(0, .01**2). Split by magnitude at its median.
        boundary = 0.006744897501960817
        return {"s0": (0., boundary), "s1": (boundary, np.pi)}[source]
    limit = {"CheetahRun": np.pi, "WalkerWalk": 1.000001,
             "ReacherEasy": 1.0, "ReacherHard": 1.0, "FingerTurnHard": 1.0,
             "FingerSpin": np.pi, "HopperHop": np.pi}[task]
    return {"s0": (-limit, 0.0), "s1": (0.0, limit)}[source]


def native_env(task, source="s0"):
    from mujoco_playground import registry

    config = registry.get_default_config(task)
    config.update({"action_repeat": 1, "vision": False, "episode_length": 1000})
    env = registry.load(task, config=config)
    if task == "FishSwim" and FISH_BODY_SCALE[source] != 1.:
        import mujoco
        from mujoco import mjx

        model = env.mj_model
        bodies = [model.body(name).id for name in ("torso", "tail1", "tail2", "finright", "finleft")]
        model.body_mass[bodies] *= FISH_BODY_SCALE[source]
        model.body_inertia[bodies] *= FISH_BODY_SCALE[source]
        mujoco.mj_setConst(model, mujoco.MjData(model))
        env._mjx_model = mjx.put_model(model)
    return env


def source_feature(task, env):
    if task == "FingerTurnHard":
        target = int(env.mj_model.body("target").mocapid[0])
        hinge = int(env.mj_model.joint("hinge").id)
        return lambda state: state.data.mocap_pos[target, 2] - state.data.xanchor[hinge, 2]
    if task == "CartpoleSwingup":
        hinge = int(env.mj_model.joint("hinge_1").qposadr[0])
        return lambda state: abs(state.data.qpos[hinge] - np.pi)
    if task in ("ReacherEasy", "ReacherHard"):
        target = int(env.mj_model.body("target").mocapid[0])
        return lambda state: state.data.mocap_pos[target, 0]
    if task in ("FingerSpin", "HopperHop"):
        joint = "hinge" if task == "FingerSpin" else "rooty"
        index = int(env.mj_model.joint(joint).qposadr[0])
        return lambda state: state.data.qpos[index]
    index = {"CheetahRun": 3, "WalkerWalk": 0}[task]
    return lambda state: state.obs[index]


@lru_cache(maxsize=3)
def _native_task(task, physics_source):
    import jax

    env = native_env(task, physics_source)
    step_batch = jax.jit(jax.vmap(env.step))
    if task == "FishSwim":
        reset_batch = jax.jit(jax.vmap(lambda seeds: env.reset(jax.random.PRNGKey(seeds[0]))))
        return env, reset_batch, step_batch
    reset_feature = source_feature(task, env)

    def sample_source(seeds, lower, upper):
        def trial(i):
            state = env.reset(jax.random.PRNGKey(seeds[i]))
            feature = reset_feature(state)
            return i + 1, (lower <= feature) & (feature < upper), state

        def rejected(result):
            count, accepted, _ = result
            return (count < seeds.size) & ~accepted

        _, accepted, state = jax.lax.while_loop(rejected, lambda result: trial(result[0]), trial(0))
        return state, accepted

    reset_batch = jax.jit(jax.vmap(sample_source, in_axes=(0, None, None)))
    return env, reset_batch, step_batch


class _SourceEnv:
    horizon = 1000

    def __init__(self, task, source, num_envs, seed):
        self.bounds = source_bounds(task, source)
        native, self._sample, self._step = _native_task(task, source if task == "FishSwim" else "s0")
        self.action_size = native.action_size
        self.control_dt = float(native.dt)
        self._speed_index = (int(native.mj_model.sensor("torso_subtreelinvel").adr[0])
                             if task == "CheetahRun" else None)
        self.num_envs = num_envs
        self._rng = np.random.default_rng(seed)
        self._elapsed = np.zeros(num_envs, dtype=int)

    def _source_states(self, seeds):
        # Historical reset uses the second child stream for native reset attempts.
        streams = [np.random.default_rng(np.random.SeedSequence(int(s)).spawn(2)[1]) for s in seeds]
        trials = np.stack([rng.integers(0, 2**32, size=64, dtype=np.uint32) for rng in streams])
        if self.bounds is None:
            return self._sample(trials)
        state, accepted = self._sample(trials, *self.bounds)
        if not np.asarray(accepted).all():
            raise RuntimeError("source reset exhausted 64 native attempts")
        return state

    def reset(self, seeds):
        if len(seeds) != self.num_envs:
            raise ValueError("provide one reset seed per environment")
        self._state = self._source_states(seeds)
        self._elapsed.fill(0)
        return np.asarray(self._state.obs)

    def step(self, actions):
        self._state = self._step(self._state, np.asarray(actions, dtype=np.float32))
        self._elapsed += 1
        native_done = np.asarray(self._state.done, dtype=bool)
        info = self._state.info
        cutoff = np.asarray(info.get("truncation", info.get("truncated", False)), dtype=bool)
        terminated = native_done & ~cutoff
        truncated = cutoff | ((self._elapsed >= self.horizon) & ~terminated)
        return np.asarray(self._state.obs), np.asarray(self._state.reward), terminated, truncated

    def forward_speed(self):
        """Signed torso subtree center-of-mass velocity along world x, in m/s."""
        if self._speed_index is None:
            raise ValueError("forward_speed is defined for CheetahRun")
        return np.asarray(self._state.data.sensordata)[:, self._speed_index]

    def reset_done(self, next_obs, done):
        import jax

        indices = np.flatnonzero(done)
        if not len(indices):
            return next_obs
        seeds = self._rng.integers(0, 2**32, size=len(indices), dtype=np.uint32)
        replacement = self._source_states(seeds)
        if len(indices) == self.num_envs:
            self._state = replacement
        else:
            self._state = jax.tree.map(
                lambda old, new: old.at[indices].set(new), self._state, replacement
            )
        self._elapsed[indices] = 0
        return np.asarray(self._state.obs)


def create_env(task, source, num_envs, seed):
    return _SourceEnv(task, source, num_envs, seed)
