"""Uploader-side dynamics, candidate advantage specifications and local scoring."""
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from .data import load_episode, read_json, write_json
from .policies import load_policy
from .rkme import Specification


BACKBONES = ("pam", "pcm", "adm", "adm-v2")
SCORES = ("model-return", "paired-gap", "projected-gap")


def reward_bounds(task):
    if task in ("CheetahRun", "WalkerWalk", "ReacherEasy", "FingerTurnHard"):
        return (0., 1.)
    return None


def _implementation(method):
    if method in ("pam", "pcm"):
        from . import policy_dynamics as module
    elif method in ("adm", "adm-v2"):
        from . import any_step as module
    else:
        raise ValueError(f"unknown dynamics model: {method}")
    return module


def _source_groups(source_path, catalog):
    # Each manifest represents one authorized task pool. Keep behavior identities
    # for PCM; load only the post-qualification specification trajectories.
    sources = read_json(source_path)["policies"]
    if sources.keys() != catalog["policies"].keys():
        raise ValueError("the source pool and the catalog must contain the same policies")
    h = catalog["settings"]["horizon"]
    return {name: [load_episode(p, h) for p in sources[name]["episodes"]] for name in sorted(sources)}


def train_dynamics(source_path, catalog_path, out, method, *, span=1, steps=4000, seed=0, device="cpu"):
    started = perf_counter()
    catalog = read_json(catalog_path)
    groups = _source_groups(source_path, catalog)
    if method == "pcm" and sum(bool(eps) for eps in groups.values()) < 2:
        raise ValueError("PCM training needs trajectories from at least two behavior policies")
    episodes = [ep for group in groups.values() for ep in group]
    return fit_dynamics(episodes, catalog["settings"], out, method, span=span, steps=steps,
                        seed=seed, device=device, provenance={"behaviors": len(groups)}, started=started)


def fit_dynamics(episodes, settings, out, method, *, span, steps, seed, device, provenance, started):
    """Fit on ordered episodes from an authorized source pool or a public mixed-behavior log."""
    import torch
    if steps < 1 or span < 1 or span > settings["horizon"]:
        raise ValueError("training requires positive steps and a span within the horizon")
    if method in ("pam", "pcm") and span != 1:
        raise ValueError("PAM and PCM are one-step models")
    first = episodes[0]
    config = dict(method=method, state_dim=first.obs.shape[1], action_dim=first.actions.shape[1], span=span)
    module = _implementation(method)
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(seed)
        model = module.make_model(**config)
    module.fit_model(model, episodes, steps=steps, seed=seed, device=device)
    metadata = dict(config=config, settings=settings, seed=seed, steps=steps, episodes=len(episodes),
                    transitions=sum(len(ep.rewards) for ep in episodes),
                    fit_seconds=perf_counter() - started, **provenance)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        pending = Path(tmp) / "model.pt"
        torch.save({**metadata, "weights": model.state_dict()}, pending)
        pending.replace(out)
    return metadata


def load_dynamics(path, settings, device, *, include_seed=False):
    from inspect import signature
    import torch
    options = {"weights_only": True} if "weights_only" in signature(torch.load).parameters else {}
    checkpoint = torch.load(path, map_location="cpu", **options)
    if checkpoint["settings"] != settings:
        raise ValueError("dynamics and catalog settings differ")
    config = checkpoint["config"]
    model = _implementation(config["method"]).make_model(**config)
    model.load_state_dict(checkpoint["weights"])
    model = model.to(device).eval()
    if include_seed:
        return model, config, checkpoint.get("seed")
    return model, config


def train_projections(source_path, catalog_path, model_path, out, *, samples=256, ridge=1e-3,
                      seed=0, device="cpu", candidates=None):
    from .advantage import fit_projection
    started = perf_counter()
    catalog = read_json(catalog_path)
    if catalog.get("size") is None:
        raise ValueError("published advantage bases require reduced specifications")
    cfg = catalog["settings"]
    model, config = load_dynamics(model_path, cfg, device)
    groups = _source_groups(source_path, catalog)
    probes = [ep for group in groups.values() for ep in group]
    out = Path(out)
    if out.exists():
        raise FileExistsError(f"use a new directory for the projections: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "projections"
        stage.mkdir()
        files, rejected = {}, {}
        for i, name in enumerate(sorted(groups if candidates is None else candidates)):
            row = catalog["policies"][name]
            policy = load_policy(row["policy"], seed=seed)
            basis = Specification.load(Path(catalog_path).parent / row["spec"])
            try:
                g = fit_projection(model, policy, probes, basis, np.asarray(cfg["mean"]), np.asarray(cfg["scale"]),
                                   cfg["horizon"], cfg["gamma"], samples=samples, ridge=ridge, seed=seed)
            except FloatingPointError as error:
                rejected[name] = str(error)
                continue
            files[name] = f"g-{i}.npz"
            g.save(stage / files[name])
        info = dict(settings=cfg, config=config, policies=files, rejected=rejected, samples=samples, ridge=ridge,
                    fit_seconds=perf_counter() - started)
        write_json(stage / "index.json", info)
        stage.rename(out)
    return info


class SourceScorer:
    """Reuse side. Only public candidate artifacts and local request data are opened."""
    def __init__(self, method, catalog_path, catalog, query, episodes, *, dynamics, projections,
                 probes, seed, device):
        self.method, self.catalog, self.root = method, catalog, Path(catalog_path).parent
        self.episodes, self.query, self.probes, self.seed = episodes, query, probes, seed
        cfg = catalog["settings"]
        self.horizon, self.gamma = cfg["horizon"], cfg["gamma"]
        self.bounds = reward_bounds(cfg.get("task"))
        if method == "projected-gap":
            if projections is None:
                raise ValueError("projected-gap requires a projection directory")
            self.project_dir = Path(projections)
            index = read_json(self.project_dir / "index.json")
            if index["settings"] != cfg:
                raise ValueError("projections and catalog settings differ")
            self.config, self.files = index["config"], index["policies"]
            self.rejected = index["rejected"]
        else:
            if dynamics is None:
                raise ValueError(f"{method} requires a dynamics checkpoint")
            self.model, self.config = load_dynamics(dynamics, cfg, device)

    def score(self, name):
        from .advantage import rollout_return, paired_gap, projected_gap
        row = self.catalog["policies"][name]
        diag = {}
        if self.method == "projected-gap":
            if name not in self.files:
                return dict(status="unavailable", value=None,
                            reason=self.rejected.get(name, "projection was not built for this candidate"))
            g = Specification.load(self.project_dir / self.files[name])
            source = Specification.load(self.root / row["spec"])
            val = projected_gap(g, self.query, source, self.horizon, self.gamma)
        else:
            policy = load_policy(row["policy"], seed=self.seed)
            if self.method == "paired-gap":
                val = paired_gap(self.model, policy, self.episodes, self.horizon, self.gamma,
                                 probes_per_episode=self.probes, seed=self.seed)
            else:
                prefix = 0
                if self.catalog["settings"].get("dope_protocol") == "adm-v2" and self.config["method"] in ("adm", "adm-v2"):
                    prefix = min(self.config["span"], 5) - 1
                    diag["logged_prefix_steps"] = prefix
                val = rollout_return(self.model, policy, self.episodes, self.horizon, self.gamma,
                                     seed=self.seed, diagnostics=diag, reward_bounds=self.bounds, prefix_steps=prefix)
        return dict(status="ok", value=float(val), **diag) if np.isfinite(val) else dict(
            status="unavailable", value=None, reason="nonfinite estimate", **diag)
