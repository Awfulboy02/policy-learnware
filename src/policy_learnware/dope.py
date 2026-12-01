"""D4RL v2 logs and frozen DOPE policies for the three locomotion tasks."""
import json
from pathlib import Path

import numpy as np


TASKS = {"halfcheetah": "HalfCheetah-v2", "hopper": "Hopper-v2", "walker2d": "Walker2d-v2"}
SPLITS = ("medium-replay", "medium-expert")
PROTOCOLS = ("google", "pcm", "adm-v2")


def candidate_specs(catalog, task, protocol):
    """Resolve the paper's ordered roster against the shared Google JSONL manifest."""
    if protocol not in PROTOCOLS:
        raise ValueError(f"unknown DOPE protocol {protocol!r}")
    catalog = Path(catalog)
    with catalog.open() as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    by_id = {row["policy_id"]: row for row in rows if row["task"] == TASKS[task]}
    count = 10 if (task, protocol) == ("walker2d", "adm-v2") else 11
    policies = {}
    for index in range(count):
        name = f"dope-{task}-online-{index}"
        row = by_id[name]
        sampler, = [file for file in row["payload_files"] if file.endswith(".sampler.onnx")]
        path = (catalog.parent / row["payload_location"] / sampler).resolve()
        policies[name] = {"policy": {"kind": "dope_onnx", "path": str(path), "action_mode": protocol}}
    return policies


def episode_bounds(data):
    """Return start, exclusive stop and complete-episode indices for a D4RL v2 HDF5 log."""
    terminated = np.asarray(data["terminals"], dtype=bool).reshape(-1)
    truncated = np.asarray(data["timeouts"], dtype=bool).reshape(-1)
    stops = np.flatnonzero(terminated | truncated) + 1
    starts = np.r_[0, stops][:-1]
    complete = np.flatnonzero((stops - starts == 1000) | terminated[stops - 1])
    return starts, stops, complete


def prepare_request(dataset, directory, budget, seed, split):
    """Sample complete episodes. A short timeout can be a replay-buffer fragment."""
    import h5py

    if split not in SPLITS:
        raise ValueError(f"unknown D4RL v2 split {split!r}")
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    with h5py.File(dataset) as data:
        starts, stops, complete = episode_bounds(data)
        if budget is None:
            chosen = complete
        else:
            if not 1 <= budget <= len(complete):
                raise ValueError(f"requested {budget} episodes but found {len(complete)} complete episodes")
            chosen = np.random.default_rng(seed).choice(complete, budget, replace=False)
        for idx in chosen:
            segment = slice(starts[idx], stops[idx])
            path = directory / f"episode-{idx}.npz"
            extra = {}
            if "infos/action_log_probs" in data:
                extra["behavior_log_prob"] = np.asarray(data["infos/action_log_probs"][segment]).reshape(-1)
            np.savez_compressed(path, observations=data["observations"][segment],
                                actions=data["actions"][segment], rewards=data["rewards"][segment],
                                next_observations=data["next_observations"][segment],
                                terminated=data["terminals"][segment], truncated=data["timeouts"][segment], **extra)
            paths.append(str(path))
    return {"episodes": paths, "split": f"{split}-v2", "reference_episode_indices": chosen.tolist(),
            "dataset": str(Path(dataset).resolve()), "selection_seed": seed, "complete_episodes": len(complete)}


def _pcm_sampler(path):
    """PCM uses the same SAC weights but exponentiates the raw log standard deviation."""
    import onnx

    model = onnx.load(str(path))
    clip, = [node for node in model.graph.node if node.op_type == "Clip" and "log_std" in node.output]
    clip.op_type = "Identity"
    del clip.input[1:]
    del clip.attribute[:]
    return model.SerializeToString()


class DopePolicy:
    def __init__(self, path, seed=0, action_mode="google"):
        import onnxruntime as ort

        if action_mode not in PROTOCOLS:
            raise ValueError(f"unknown DOPE action protocol {action_mode!r}")
        self.action_mode = action_mode
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        graph = _pcm_sampler(path) if action_mode == "pcm" else str(path)
        self.actor = ort.InferenceSession(graph, options, providers=["CPUExecutionProvider"])
        self.sampler_path = Path(path)
        self.density = None
        self.action_dim = next(node.shape[-1] for node in self.actor.get_inputs() if node.name == "noise")
        self.rng = np.random.default_rng(seed)

    def draw_noise(self, size, rng):
        shape = (size, self.action_dim)
        if self.action_mode == "google":
            return rng.standard_normal(shape).astype(np.float32)
        # ADM-v2 takes tanh(mean). PCM uses tanh(mean + exp(raw_log_std)).
        return np.full(shape, 1 if self.action_mode == "pcm" else 0, dtype=np.float32)

    def act_with_noise(self, observations, noise):
        observations = np.asarray(observations, dtype=np.float32)
        actions, = self.actor.run(["action"], {"observations": np.atleast_2d(observations),
                                              "noise": np.atleast_2d(np.asarray(noise, dtype=np.float32))})
        return actions[0] if observations.ndim == 1 else actions

    def sample(self, observations, rng):
        noise = self.draw_noise(len(np.atleast_2d(observations)), rng)
        return self.act_with_noise(observations, noise)

    def __call__(self, observations):
        return self.sample(observations, self.rng)

    def log_prob(self, observations, actions):
        """Joint density of the squashed stochastic SAC in environment action coordinates."""
        if self.action_mode != "google":
            raise ValueError("deterministic DOPE action has no continuous density")
        if self.density is None:
            import onnxruntime as ort
            options = ort.SessionOptions()
            options.intra_op_num_threads = options.inter_op_num_threads = 1
            name = self.sampler_path.name.removesuffix(".sampler.onnx") + ".log_prob.onnx"
            self.density = ort.InferenceSession(str(self.sampler_path.with_name(name)), options,
                                                providers=["CPUExecutionProvider"])
        obs = np.atleast_2d(np.asarray(observations, np.float32))
        act = np.atleast_2d(np.asarray(actions, np.float32))
        if not np.isfinite(act).all() or np.any(np.abs(act) > 1):
            raise ValueError("action outside the Google SAC action domain")
        result, = self.density.run(["log_probs"], {"observations": obs, "actions": act})
        return result
