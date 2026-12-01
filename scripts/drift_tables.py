"""Offline judge reports for v0.3. No training, policy calls or environment rollouts."""
import argparse
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from policy_learnware.data import read_json, write_json
from policy_learnware.selection_archive import dmc_records, dmc_random4_records, dope_records, scored_record


def mean(values):
    finite = [v for v in values if v is not None and np.isfinite(v)]
    return float(np.mean(finite)) if finite else None


def groups(rows, fields):
    buckets = defaultdict(list)
    for row in rows:
        buckets[tuple(row.get(f) for f in fields)].append(row)
    return buckets


ARM_FIELDS = ("benchmark", "task", "split", "protocol", "horizon", "gamma", "units", "model", "arm", "k")
REQUEST_FIELDS = ARM_FIELDS[:7] + ("pool_size", "request", "seed")
LOSSES = ("recall", "rerank", "regret")


def arm_summary(rows):
    result = []
    for key, batch in groups(rows, ARM_FIELDS).items():
        requests = groups(batch, ("request",))
        per_request = {}
        for (request,), panel in requests.items():
            valid = [r for r in panel if r["regret"] is not None]
            per_request[request] = {f: mean(r[f] for r in valid) for f in (*LOSSES, "chosen_return")}
        valid = {name: r for name, r in per_request.items() if r["regret"] is not None}
        worst = max(valid, key=lambda name: valid[name]["regret"]) if valid else None
        times = [r["seconds"] for r in batch if r["seconds"] is not None]
        result.append(dict(zip(ARM_FIELDS, key)) | dict(
            requests=len(requests), returned_requests=len(valid), attempts=len(batch),
            attempts_with_value=sum(r["regret"] is not None for r in batch),
            valid_subset_fraction=mean(mean(r["valid_subsets"]/r["subsets"] for r in panel if "subsets" in r)
                                       for panel in requests.values()),
            **{f: mean(r[f] for r in valid.values()) for f in (*LOSSES, "chosen_return")},
            recall_all_requests=mean(mean(r.get("recall_all_subsets", r["recall"]) for r in panel)
                                     for panel in requests.values()),
            worst_request=worst,
            regret_without_worst=mean(r["regret"] for name, r in valid.items() if name != worst),
            seconds_p50=float(np.median(times)) if times else None,
            seconds_p95=float(np.percentile(times, 95)) if times else None))
    return result


def selection_table(rows, dmc_margin=0., dope_margin=0.):
    if not rows:
        raise ValueError("no archived request scores found")
    if min(dmc_margin, dope_margin) < 0:
        raise ValueError("oracle margins must be nonnegative")
    paired = []
    judge_panels = {}
    for row in rows:
        margin = dmc_margin if row["benchmark"] == "DMC" else dope_margin
        single_arm = row["status"] != "expectation"
        row["selection_within_oracle_margin"] = (
            row["regret"] <= margin if single_arm and row["regret"] is not None else None)
        row["shortlist_within_oracle_margin"] = (
            row["recall"] <= margin if single_arm and row["recall"] is not None else None)
        if "judge" in row:
            key = (row["task"], row["split"], row["request"], row["protocol"], row["horizon"], row["gamma"])
            values = row.pop("judge")
            if key in judge_panels and judge_panels[key] != values:
                raise ValueError(f"mixed judge episodes for {key}")
            judge_panels[key] = values
    for key, panel in groups(rows, REQUEST_FIELDS).items():
        entries = {(r["model"], r["arm"]): r for r in panel}
        if len(entries) != len(panel):
            raise ValueError(f"duplicate request/method/arm in {key}")
        for r in panel:
            if r["regret"] is not None and not np.isclose(r["regret"], r["recall"] + r["rerank"]):
                raise ValueError(f"invalid regret decomposition: {key}")
        for a in panel:
            if a["arm"] != "rkme-4":
                continue
            for b in panel:
                same_reranker = a["model"] == b["model"] and b["arm"] in ("all", "random-4", "random-expectation-4")
                fixed_list = b["arm"] == "rkme-4" and a["model"] < b["model"]
                if not (same_reranker or fixed_list or b["arm"] == "raw"):
                    continue
                if a["episodes"] != b["episodes"] or (fixed_list and set(a["shortlist"]) != set(b["shortlist"])):
                    continue
                paired.append(dict(zip(REQUEST_FIELDS, key)) | dict(
                    model=a["model"], arm=a["arm"], other_model=b["model"], other_arm=b["arm"],
                    both_returned=all(r["regret"] is not None for r in (a, b)),
                    **{f"{f}_delta": None if a[f] is None or b[f] is None else a[f]-b[f] for f in LOSSES}))
    return dict(rows=rows, by_task=arm_summary(rows), paired_rkme4_minus_other=paired,
                oracle_point_margins=dict(DMC_raw=dmc_margin, DOPE_pool_range=dope_margin),
                judge_panels=[dict(task=k[0], split=k[1], request=k[2], protocol=k[3], horizon=k[4],
                                   gamma=k[5], episode_returns=v) for k,v in judge_panels.items()])


TRACE_PANEL = ("benchmark", "task", "split", "protocol", "request", "reference", "model", "model_seed",
               "gamma", "prefix_steps", "return_scope", "rollout_span", "checkpoint_seed")
PATHS = ("A", "B", "C")


def trace_tables(rows, margin, seed, draws):
    """Rank only matched reset panels; compare predicted and true returns at the same prefix."""
    if not rows or margin < 0 or draws <= 0:
        raise ValueError("need trace rows, nonnegative tie margin and positive bootstrap count")
    rng = np.random.default_rng(seed)
    metrics, pairs, evidence = [], [], []
    for panel_key, batch in groups(rows, TRACE_PANEL).items():
        panel = dict(zip(TRACE_PANEL, panel_key))
        by_h = groups(batch, ("horizon",))
        first_flip = {}
        for (h,), at_h in sorted(by_h.items()):
            cells = {(r["policy"], r["episode"], r["mode"]): r for r in at_h}
            if len(cells) != len(at_h):
                raise ValueError(f"duplicate path, policy or paired reset in {panel}, horizon {h}")
            names = sorted({r["policy"] for r in at_h})
            ids = sorted({r["episode"] for r in at_h})
            if set(cells) != {(p, i, mode) for p in names for i in ids for mode in PATHS}:
                raise ValueError(f"incomplete A/B/C or unequal paired resets in {panel}, horizon {h}")
            context = panel | dict(horizon=h)
            for i in ids:
                actual = {cells[p,i,mode].get("actual_reset") for p in names for mode in PATHS}
                if len(actual) > 1:
                    raise ValueError(f"reset {i} resolved to different starts across candidates")
            for p in names:
                for i in ids:
                    base = cells[p, i, "A"]
                    for mode in ("B", "C"):
                        r = cells[p, i, mode]
                        if (not np.isclose(base["true_return"], r["true_return"])
                            or base["observed_steps"] != r["observed_steps"]):
                            raise ValueError(f"unmatched true prefix for {p}, reset {i}, horizon {h}")
            for (p, mode), samples in groups(at_h, ("policy", "mode")).items():
                valid = [r for r in samples if r["pred_return"] is not None and np.isfinite(r["pred_return"])]
                errors = [r["pred_return"] - r["true_return"] for r in valid]
                dims = [r["state_rmse_by_dim"] for r in valid if r.get("state_rmse_by_dim") is not None]
                metrics.append(context | dict(
                    policy=p, mode=mode, episodes=len(samples), finite=len(valid), signed_bias=mean(errors),
                    mean_observed_steps=mean(r["observed_steps"] for r in samples),
                    full_observed_horizon=sum(r["observed_steps"] == h for r in samples),
                    truncated_before_horizon=sum(r.get("truncated",False) and r["observed_steps"] < h for r in samples),
                    predicted_only_termination=sum(r.get("pred_termination_step") is not None and
                                                   r.get("true_termination_step") is None for r in valid),
                    missed_termination=sum(r.get("true_termination_step") is not None and
                                           r.get("pred_termination_step") is None for r in valid),
                    return_mae=mean(abs(e) for e in errors), mean_true_return=mean(r["true_return"] for r in samples),
                    mean_pred_return=mean(r["pred_return"] for r in valid),
                    mean_state_rmse_by_dim=np.mean(dims, axis=0).tolist() if dims else None,
                    **{f: mean(r.get(f) for r in valid) for f in ("state_rmse", "reward_mae", "action_rmse", "survival_mae")},
                    first_nonfinite_step=min((r["first_nonfinite_step"] for r in samples
                                              if r.get("first_nonfinite_step") is not None), default=None),
                    first_reward_oob_step=min((r["first_reward_oob_step"] for r in samples
                                               if r.get("first_reward_oob_step") is not None), default=None),
                    episodes_with_return_bound=sum(r.get("return_oob") is not None for r in samples),
                    oob_returns=sum(bool(r.get("return_oob")) for r in samples),
                    nonfinite_episodes=sum(r.get("first_nonfinite_step") is not None for r in samples),
                    early_true_termination=sum(r.get("true_termination_step") is not None for r in samples),
                    mean_termination_step_error=mean(r["pred_termination_step"]-r["true_termination_step"] for r in valid
                        if r.get("pred_termination_step") is not None and r.get("true_termination_step") is not None)))
            bootstrap_ids = rng.integers(len(ids), size=(draws, len(ids)))
            for left, right in combinations(names, 2):
                true = np.array([cells[left,i,"A"]["true_return"]-cells[right,i,"A"]["true_return"] for i in ids])
                gap = float(true.mean())
                lo, hi = (float(x) for x in np.quantile(true[bootstrap_ids].mean(axis=1), [.025, .975]))
                censored = any(cells[p,i,"A"].get("true_termination_step") is None and cells[p,i,"A"]["observed_steps"] < h
                               for p in (left, right) for i in ids)
                full_support = all(cells[p,i,"A"]["observed_steps"] == h for p in (left, right) for i in ids)
                if censored:
                    reliability = "censored"
                elif len(true) > 1 and lo >= -margin and hi <= margin:
                    reliability = "practical_tie"
                elif len(true) > 1 and (lo > margin or hi < -margin):
                    reliability = "separated"
                else:
                    reliability = "uncertain"
                signs, gaps = {}, {}
                for mode in PATHS:
                    estimates = [[cells[p,i,mode]["pred_return"] for p in (left, right)] for i in ids]
                    pred = np.asarray(estimates, dtype=float)
                    # Abstain on any incomplete episode. Dropping failed resets can reverse the pair.
                    delta = float((pred[:,0]-pred[:,1]).mean()) if np.isfinite(pred).all() else None
                    if delta is None:
                        status = "unavailable"
                    elif not full_support:
                        status = "observed_prefix_only"
                    elif abs(delta) <= margin:
                        status = "tie"
                    elif reliability != "separated":
                        status = "unresolved_truth"
                    else:
                        status = "correct" if gap*delta > 0 else "reversed"
                    signs[mode], gaps[mode] = status, delta
                    if status == "reversed":
                        first_flip.setdefault((left, right, mode), h)
                    pairs.append(context | dict(left=left, right=right, mode=mode, episodes=len(ids),
                         full_model_support=full_support, true_gap=gap, paired_ci95=[lo,hi], truth=reliability, predicted_gap=delta, order=status,
                         first_observed_reversal=first_flip.get((left,right,mode))))
                def shift(m, n):
                    return None if gaps[m] is None or gaps[n] is None else gaps[m]-gaps[n]
                evidence.append(context | dict(left=left, right=right, truth=reliability, full_model_support=full_support,
                    A=signs["A"], B=signs["B"], C=signs["C"], B_minus_A_gap=shift("B","A"),
                    C_minus_B_gap=shift("C","B"), A_reversed=signs["A"] == "reversed",
                    new_B_reversal=signs["A"]=="correct" and signs["B"]=="reversed",
                    new_C_reversal=signs["B"]=="correct" and signs["C"]=="reversed"))
    return dict(metrics=metrics, pairs=pairs, path_evidence=evidence,
                settings=dict(raw_return_tie_margin=margin, paired_episode_bootstrap_draws=draws, seed=seed))


def evidence_table(selection, trace, replacement=None, replacement_label="qualified"):
    """Diagnostic observations conditional on the logged target, candidate set and horizon."""
    rows = selection["rows"]
    patterns = groups(trace.get("path_evidence", []), TRACE_PANEL + ("horizon",))
    link_fields = ("benchmark","task","split","protocol","request","model","gamma")
    arms = {"original": groups(rows, link_fields)}
    if replacement is not None:
        arms[replacement_label] = groups(replacement["rows"], link_fields)
    metric_panels = groups(trace.get("metrics", []), TRACE_PANEL + ("horizon",))
    joined = []
    for key, batch in patterns.items():
        context = dict(zip(TRACE_PANEL + ("horizon",), key))
        match = tuple(context[k] for k in link_fields)
        for arm in arms.get(context["reference"], {}).get(match, ()):
            if arm["arm"] != "rkme-4" or arm["seed"] != context["model_seed"]:
                continue
            inside = [p for p in batch if p["left"] in arm["shortlist"] and p["right"] in arm["shortlist"]]
            reliable = [p for p in inside if p["truth"] == "separated" and p["full_model_support"]]
            counts = {flag: sum(p[flag] for p in reliable)
                      for flag in ("A_reversed","new_B_reversal","new_C_reversal")}
            a_heads = [m for m in metric_panels[key] if m["mode"] == "A" and m["policy"] in arm["shortlist"]
                       and m["finite"] == m["episodes"]]
            biases = [m["signed_bias"] for m in a_heads]
            joined.append(context | dict(
                valid_A_heads=len(a_heads), A_mean_signed_bias=mean(biases),
                A_candidate_bias_range=max(biases)-min(biases) if len(biases) >= 2 else None,
                A_state_rmse=mean(m["state_rmse"] for m in a_heads),
                A_reward_mae=mean(m["reward_mae"] for m in a_heads),
                A_survival_mae=mean(m["survival_mae"] for m in a_heads), arm=arm["arm"], seed=arm["seed"], units=arm["units"],
                recall=arm["recall"], rerank=arm["rerank"], status=arm["status"],
                selected=arm["selected"], finite_oob=arm["oob"], nonfinite=arm["nonfinite"],
                diagnosed_pairs=len(inside), shortlist_pairs=arm["k"]*(arm["k"]-1)//2,
                separated_truth_pairs=len(reliable), **counts))
    changes = []
    if replacement is not None:
        judge_fields = ("task","split","request","protocol","horizon","gamma")
        orig_judges = groups(selection.get("judge_panels", []), judge_fields)
        new_judges = groups(replacement.get("judge_panels", []), judge_fields)
        fields = REQUEST_FIELDS + ("model", "arm", "k")
        other = groups(replacement["rows"], fields)
        for key, baseline in groups(rows, fields).items():
            if key not in other:
                continue
            if len(other[key]) != 1 or len(baseline) != 1:
                raise ValueError(f"ambiguous reference controls for {key}")
            a, b = baseline[0], other[key][0]
            # Normalized DOPE labels and raw DMC labels are never compared across groups.
            judge_key = tuple(a[k] for k in judge_fields)
            verified = judge_key in orig_judges and judge_key in new_judges
            if verified and orig_judges[judge_key] != new_judges[judge_key]:
                raise ValueError(f"unequal per-policy judge panels: {judge_key}")
            av, bv = a["regret"], b["regret"]
            if av is not None and bv is not None:
                oracle_a = a["chosen_return"] + av*a.get("scale", 1.0)
                oracle_b = b["chosen_return"] + bv*b.get("scale", 1.0)
                if not np.isclose(oracle_a, oracle_b):
                    raise ValueError(f"different judge oracles across reference controls: {key}")
            changes.append(dict(zip(fields, key)) | dict(original_status=a["status"], replacement_status=b["status"],
                original_shortlist=a["shortlist"], replacement_shortlist=b["shortlist"],
                judge_check="paired_episode_returns" if verified else (
                    "pool_oracle_only" if av is not None and bv is not None else "unverified"),
                **{f"{f}_change": None if a[f] is None or b[f] is None else b[f]-a[f] for f in LOSSES}))
    return dict(selection_and_path=joined, reference_replacement_minus_original=changes,
                dope_log_strata=[r for r in selection["by_task"] if r["benchmark"]=="DOPE"],
                interpretation={
                    "reference": "Reference comparisons require the same held-out judge, source mixture and pool. "
                                 "The archived oracle check cannot verify per-reset identity by itself.",
                    "paths": "A reversals warrant checking one-step state, reward and termination errors. "
                             "New B/C reversals warrant checking accumulation/action feedback on that pair.",
                    "coverage": "Shortlist loss and log strata describe selection or log sensitivity. "
                                "They do not establish occupancy coverage; inspect reference replacement and judge traces.",
                    "sample": "Counts describe measured pairs with separated paired truth. Candidate pairs or horizons "
                              "are not independent replicates."})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("selection", help="Table 1: archived judge regret decomposition")
    p.add_argument("--dmc-full", type=Path, help="v02 DMC frozen AM full / live Top-4 score tree")
    p.add_argument("--dmc-random4", nargs=2, action="append", type=Path, metavar=("TASK_RANKINGS","TRUTH"),
                   help="exact random subsets from one DMC task’s full model rankings and independent truth.json")
    p.add_argument("--dmc-ablation", type=Path, help="v02 DMC per-request raw, FQE and AM baseline scores")
    p.add_argument("--scored", nargs=2, action="append", type=Path, metavar=("SCORE","RANKING"),
                   help="new DMC evaluation.score JSON and its original ranking (repeat per arm)")
    p.add_argument("--dope", type=Path, help="v02 request-results.tar.gz or extracted results tree")
    p.add_argument("--dmc-margin", type=float, default=0., help="near-oracle point margin in DMC raw return")
    p.add_argument("--dope-margin", type=float, default=0., help="near-oracle point margin in pool-range units")
    p.add_argument("--dope-judges", type=Path, help="judges/<env>/<action protocol> tree for original pool scales")
    p = commands.add_parser("prefix", help="Table 2: held-out A/B/C prefix traces and paired candidate orders")
    p.add_argument("--traces", nargs="+", required=True, type=Path, help="judge-only JSONL files")
    p.add_argument("--tie-margin", type=float, default=0., help="practical tie width in raw discounted return units")
    p.add_argument("--draws", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p = commands.add_parser("evidence", help="Table 3: link measured reversals, recall and reference controls")
    p.add_argument("--selection", required=True, type=Path)
    p.add_argument("--prefix", required=True, type=Path)
    p.add_argument("--replacement-label", default="qualified", help="reference label on replacement diagnostic traces")
    p.add_argument("--replacement-selection", type=Path, help="same judge and request conditions, changed expert logs")
    for command in commands.choices.values():
        command.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "selection":
        rows = list(dmc_records(args.dmc_full, args.dmc_ablation))
        for rankings, truth in args.dmc_random4 or []:
            rows.extend(dmc_random4_records(rankings, truth))
        rows.extend(scored_record(score, run) for score, run in (args.scored or []))
        if args.dope:
            if not args.dope_judges:
                parser.error("--dope requires --dope-judges for the judge's return range")
            rows.extend(dope_records(args.dope, args.dope_judges))
        report = selection_table(rows, args.dmc_margin, args.dope_margin)
        if args.dmc_full:
            expected = args.dmc_full / "random4_expectation.json"
            if expected.exists():
                report["dmc_random4_published_task_expectations"] = read_json(expected)
    elif args.command == "prefix":
        rows = []
        for path in args.traces:
            with path.open() as stream:
                rows.extend(json.loads(line) for line in stream if line.strip())
        report = trace_tables(rows, args.tie_margin, args.seed, args.draws)
    else:
        replacement = read_json(args.replacement_selection) if args.replacement_selection else None
        report = evidence_table(read_json(args.selection), read_json(args.prefix), replacement, args.replacement_label)
    write_json(args.out, report)


if __name__ == "__main__":
    main()
