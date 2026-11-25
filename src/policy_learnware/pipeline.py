"""Offline simulation of separate upload, retrieval and local reuse stages."""
from collections import defaultdict
from pathlib import Path
from time import perf_counter
from tempfile import TemporaryDirectory

import numpy as np

from .data import episode_prefix, load_episode, read_json, write_json
from .policies import load_policy
from .rkme import Specification, distance, specify
from .ratio import METHODS as RATIO_METHODS
from .source_models import SCORES, SourceScorer, reward_bounds


DICE_METHODS = ("dualdice", "bestdice", "finite_dualdice", "finite_bestdice")
RANK_METHODS = ("rkme", "fqe", "am", *SCORES, *RATIO_METHODS, *DICE_METHODS)


def _visible_length(prefix, horizon):
    length = horizon if prefix is None else prefix
    if not 1 <= length <= horizon:
        raise ValueError(f"prefix must be between 1 and {horizon}")
    return length


def _candidate_pool(entries, size, seed):
    if size is None or size == len(entries):
        return sorted(entries)
    if not 1 <= size <= len(entries):
        raise ValueError(f"pool size exceeds available qualified candidates ({len(entries)})")
    rng = np.random.default_rng(seed)
    groups = defaultdict(list)
    for name in sorted(entries):
        groups[str(entries[name].get("stratum", ""))].append(name)
    # Round-robin across shuffled strata, then within strata. Prefixes are nested.
    order = rng.permutation(sorted(groups))
    groups = {key: list(rng.permutation(groups[key])) for key in order}
    pool = []
    while len(pool) < size:
        for key in order:
            if groups[key]:
                pool.append(str(groups[key].pop()))
                if len(pool) == size:
                    break
    return sorted(pool)


def build_catalog(source_path, settings_path, output, *, size=32, iterations=10, seed=0,
                  source_budget=None, source_prefix=None):
    sources = read_json(source_path)["policies"]
    if not sources:
        raise ValueError("empty qualified policy pool")
    cfg = read_json(settings_path)
    visible = _visible_length(source_prefix, cfg["horizon"])
    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"use a new catalog directory: {out}")
    # Publish specs and their index together; concurrent builds cannot mix catalogs.
    with TemporaryDirectory(dir=out.parent) as temp:
        staged = Path(temp) / "catalog"
        staged.mkdir()
        entries = {}
        for i, (name, source) in enumerate(sorted(sources.items())):
            paths = source["episodes"]
            if source_budget is not None:
                if not 1 <= source_budget <= len(paths):
                    raise ValueError(f"{name} has {len(paths)} specification episodes")
                order = np.random.default_rng(seed).permutation(len(paths))[:source_budget]
                paths = [paths[j] for j in order]
            episodes = [episode_prefix(load_episode(p, cfg["horizon"]), visible) for p in paths]
            t = perf_counter()
            spec = specify(episodes, np.array(cfg["mean"]), np.array(cfg["scale"]),
                           horizon=visible, gamma=cfg["gamma"], size=size,
                           bandwidth=cfg["bandwidth"], iterations=iterations, seed=seed)
            filename = f"spec-{i}.npz"
            spec.save(staged / filename)
            entries[name] = {"spec": filename, "policy": source["policy"],
                             "stratum": source.get("stratum", ""), "episode_count": len(paths),
                             "specification_seconds": perf_counter() - t}
        write_json(staged / "catalog.json", {"settings": cfg, "size": size, "iterations": iterations,
                                             "source_prefix": visible, "source_budget": source_budget, "source_seed": seed,
                                             "policies": entries})
        staged.rename(out)


def rank(catalog_path, requests_path, request, *, k, method, retrieval="rkme",
         budget=None, steps=4000, seed=0, device="cpu", empirical=False,
         user_prefix=None, pool_size=None, pool_seed=0, on_invalid="abstain",
         nested_random=False, progress=None, folds=2, gamma=None, dice_holdout=0,
         replay_ranking=None, dynamics=None, projections=None, probes=16, episode_seed=None,
         fqe_dir=None, retrieval_seed=None):
    call_start = perf_counter()
    catalog = read_json(catalog_path)
    cfg = catalog["settings"]
    h = cfg["horizon"]
    gamma = cfg["gamma"] if gamma is None else gamma
    if not 0 <= gamma <= 1:
        raise ValueError("gamma must lie in [0, 1]")
    if retrieval == "rkme" and gamma != cfg["gamma"]:
        raise ValueError("RKME retrieval requires specifications built with the requested gamma")
    if method not in (*RANK_METHODS, "dr+wdr"):
        raise ValueError(f"unknown estimator: {method}")
    entry = read_json(requests_path)["requests"][request]
    paths = entry["episodes"]
    ref = read_json(replay_ranking) if replay_ranking is not None else None
    default_budget = len(ref["episode_indices"]) if ref is not None else len(paths)
    n = default_budget if budget is None else budget
    if not 1 <= n <= len(paths):
        raise ValueError(f"episode budget must be in [1, {len(paths)}]")
    rng = np.random.default_rng(seed)
    if ref is not None and episode_seed is None:
        original = ref.get("reference_episode_indices", ref["episode_indices"])
        available = entry.get("reference_episode_indices", range(len(paths)))
        lookup = {idx: i for i, idx in enumerate(available)}
        if n != len(original) or not all(idx in lookup for idx in original):
            raise ValueError("replay cannot recover the original episodes; use --episode-seed to resample")
        picked = np.asarray([lookup[idx] for idx in original])
    elif n == len(paths) and "reference_episode_indices" in entry:
        picked = np.arange(n)
    else:
        chooser = rng if episode_seed is None else np.random.default_rng(episode_seed)
        picked = chooser.permutation(len(paths))[:n]
    pool = _candidate_pool(catalog["policies"], pool_size, pool_seed)
    visible = _visible_length(user_prefix, h)
    if on_invalid == "raw" and retrieval != "rkme":
        raise ValueError("Raw fallback requires RKME retrieval")
    if retrieval != "all" and not 1 <= k <= len(pool):
        raise ValueError(f"k must be in [1, {len(pool)}]")
    if method == "rkme" and retrieval != "rkme":
        raise ValueError("RKME-only selection requires RKME retrieval")
    if method not in ("rkme", "is", "wis", "pdis", "wpdis") and steps < 1:
        raise ValueError("OPE requires positive optimization steps")

    return_only = method == "model-return" and retrieval == "all"
    if method in SCORES and (empirical or (catalog.get("size") is None and not return_only) or
                             gamma != cfg["gamma"] or visible != h or catalog.get("source_prefix", h) != h):
        raise ValueError("source AM ablations require full-horizon reduced specifications at the catalog discount")
    start = perf_counter()
    episodes = [episode_prefix(load_episode(paths[i], h), visible) for i in picked]
    loaded = perf_counter()
    distances = {}
    query = None
    recall_seed = seed if retrieval_seed is None else retrieval_seed
    if (retrieval == "rkme" and replay_ranking is None) or method == "projected-gap":
        query = specify(episodes, np.asarray(cfg["mean"]), np.asarray(cfg["scale"]),
                        horizon=visible, gamma=gamma, bandwidth=cfg["bandwidth"],
                        size=None if empirical else catalog["size"],
                        iterations=catalog["iterations"], seed=recall_seed)
    if ref is not None:
        if (ref["request"], ref["pool"], ref["task"], ref["horizon"], ref["gamma"]) != (
                request, pool, cfg.get("task"), h, gamma):
            raise ValueError("replayed ranking must match the request, pool, task, horizon and discount")
        shortlist = ref["shortlist"]
        if (ref["retrieval"] != "rkme" or ref["query_kind"] != "reduced" or retrieval != "rkme"
                or len(shortlist) != k or len(set(shortlist)) != k or not set(shortlist).issubset(pool)):
            raise ValueError("replay requires a matching reduced RKME Top-k ranking")
    elif retrieval == "rkme":
        if any("spec" not in catalog["policies"][name] for name in pool):
            raise ValueError("RKME retrieval needs source specifications for the deployed policies")
        # The retrieval service needs only specifications to compute this distance.
        for name in pool:
            candidate = catalog["policies"][name]
            spec = Specification.load(Path(catalog_path).parent / candidate["spec"])
            distances[name] = distance(query, spec)
        shortlist = sorted(pool, key=lambda name: (distances[name], name))[:k]
    elif retrieval == "random":
        if nested_random:
            # Pair different k and estimators on one permutation per request.
            draw = np.random.default_rng([recall_seed, *request.encode("utf-8")])
            shortlist = draw.permutation(pool)[:k].tolist()
        else:
            shortlist = rng.choice(pool, size=k, replace=False).tolist()
    elif retrieval == "all":
        shortlist = pool
    else:
        raise ValueError(f"unknown retrieval {retrieval}")
    retrieved = perf_counter()

    methods = ("dr", "wdr") if method == "dr+wdr" else (method,)
    reports = {m: {} for m in methods}
    fit_time, candidate_times = 0.0, {}
    options = dict(steps=steps, seed=seed, device=device)

    if method in SCORES:
        scorer = SourceScorer(method, catalog_path, catalog, query, episodes, dynamics=dynamics,
                              projections=projections, probes=probes, seed=seed, device=device)
    if method == "am":
        from .ope import fit_am
        t = perf_counter()
        model = fit_am(episodes, h, **options)
        initial = np.stack([e.obs[0] for e in episodes])
        if device.startswith("cuda"):
            import torch
            torch.cuda.synchronize(device)
        fit_time = perf_counter() - t

    if dice_holdout < 0 or (dice_holdout and (method not in DICE_METHODS or dice_holdout >= n)):
        raise ValueError("DICE holdout must leave at least one training episode in the request budget")
    reason = None
    behavior = None
    if methods[0] in RATIO_METHODS:
        if any(ep.behavior_log_prob is None for ep in episodes):
            reason = "missing behavior_log_prob for the recorded actions"
        elif entry.get("common_support") is not True:
            reason = "common action support is not established"
        elif method == "mrdr" and "behavior_policy" not in entry:
            reason = "continuous MRDR requires the logging action distribution"
        elif method == "mrdr":
            behavior = load_policy(entry["behavior_policy"], seed=seed)
    elif method in DICE_METHODS and entry.get("occupancy_coverage") is not True:
        reason = "target occupancy coverage is not established for this dataset"

    if method != "rkme":
        for name in shortlist:
            t = perf_counter()
            if method in SCORES:
                batch = {method: scorer.score(name)}
            elif reason:
                batch = {m: {"status": "unavailable", "reason": reason, "value": None} for m in methods}
            else:
                policy = load_policy(catalog["policies"][name]["policy"], seed=seed)
                if methods[0] in RATIO_METHODS:
                    from .continuous_ratio import estimate_ratios
                    batch = estimate_ratios(episodes, policy, methods=methods, horizon=h, gamma=gamma,
                                            folds=folds, behavior=behavior, **options)
                elif method in DICE_METHODS:
                    from .continuous_dice import estimate_dice
                    train = episodes[:n - dice_holdout]
                    validation = episodes[n - dice_holdout:]
                    batch = {method: estimate_dice(train, policy, method=method, horizon=h, gamma=gamma,
                                                   validation_episodes=validation, **options)}
                else:
                    diag = {}
                    if method == "am":
                        value = model.value(policy, initial, h, gamma, seed=seed,
                                            diagnostics=diag if replay_ranking is not None else None,
                                            reward_bounds=reward_bounds(cfg.get("task")))
                    elif fqe_dir is not None and method == "fqe":
                        from .ope import expected_q, load_fitted_q
                        critic = load_fitted_q(Path(fqe_dir) / f"{name}.pt", cfg, name, device)
                        initials = np.stack([e.obs[0] for e in episodes])
                        value = float(expected_q(critic, initials, np.zeros(len(initials), dtype=int),
                                                 policy, np.random.default_rng([seed, 2])).mean())
                    else:
                        from .ope import fit_fqe
                        value = fit_fqe(episodes, policy, h, gamma, **options)
                    batch = {method: {"status": "ok", "value": value, **diag} if np.isfinite(value)
                             else {"status": "unavailable", "reason": "nonfinite estimate", "value": None, **diag}}
            for m in methods:
                reports[m][name] = batch[m]
            candidate_times[name] = perf_counter() - t
            if progress is not None:
                progress(len(candidate_times), len(shortlist), name)

    seconds = {"read_user_data": loaded - start, "retrieval": retrieved - loaded,
               "am_fit": fit_time, "by_candidate": candidate_times, "total": perf_counter() - start}
    runs = {}
    for m, candidates in reports.items():
        estimates = {name: r["value"] for name, r in candidates.items()}
        if m == "rkme":
            ranking = shortlist
        elif all(r["status"] == "ok" for r in candidates.values()):
            order = 1 if m in ("paired-gap", "projected-gap") else -1
            ranking = sorted(shortlist, key=lambda name: (order * estimates[name], name))
        else:
            ranking = []
        selected = ranking[0] if ranking else (shortlist[0] if on_invalid == "raw" else None)
        status = "ok" if ranking else ("raw_fallback" if selected else "unavailable")
        runs[m] = {"request": request, "split": entry["split"], "pool": pool, "shortlist": shortlist,
                   "selected": selected, "status": status, "ranking": ranking, "distances": distances,
                   "estimates": estimates, "method": m, "retrieval": retrieval,
                   "query_kind": ("empirical" if empirical else "reduced") if retrieval == "rkme" else None,
                   "episode_indices": picked.tolist(), "source_prefix": catalog.get("source_prefix", h),
                   "user_prefix": visible, "source_budget": catalog.get("source_budget"),
                   "task": cfg.get("task"), "on_invalid": on_invalid, "pool_seed": pool_seed,
                   "seed": seed, "horizon": h, "gamma": gamma,
                   "steps": None if m in ("rkme", "is", "wis", "pdis", "wpdis") else steps,
                   "device": device, "seconds": seconds}
        if "dope_protocol" in cfg:
            runs[m]["dope_protocol"] = cfg["dope_protocol"]
        if fqe_dir is not None and m == "fqe":
            runs[m].update(fqe_dir=str(fqe_dir), steps=None)
        if retrieval_seed is not None:
            runs[m]["retrieval_seed"] = retrieval_seed
        if m in SCORES or replay_ranking is not None:
            runs[m]["spec_size"] = catalog.get("size")
        if episode_seed is not None:
            runs[m]["episode_seed"] = episode_seed
        if replay_ranking is not None:
            runs[m]["replay_episode_indices"] = ref["episode_indices"]
            runs[m]["shortlist_replayed"] = True
            runs[m]["original_retrieval_seconds"] = ref["seconds"]["retrieval"]
            if method == "am":
                runs[m]["candidates"] = candidates
        if m in SCORES:
            runs[m].update(backbone=scorer.config["method"], span=scorer.config["span"],
                           estimate_kind="return" if m == "model-return" else "expert_minus_candidate",
                           candidates=candidates, steps=None)
            if m == "paired-gap":
                runs[m]["probes_per_episode"] = probes
        if "reference_episode_indices" in entry:
            runs[m]["reference_episode_indices"] = [entry["reference_episode_indices"][i] for i in picked]
        if m in (*RATIO_METHODS, *DICE_METHODS):
            runs[m]["candidates"] = candidates
        if m in ("dr", "wdr", "mrdr"):
            runs[m]["folds"] = folds
        if m in DICE_METHODS:
            runs[m]["dice_holdout"] = dice_holdout
        if len(methods) > 1:
            runs[m]["shared_timing_methods"] = list(methods)
    seconds["request_call"] = perf_counter() - call_start
    return runs if len(methods) > 1 else runs[method]
