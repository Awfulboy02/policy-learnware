"""Judge-only A/B/C diagnostics for frozen dynamics on matched candidate episodes.

A feeds observed state/action histories, B feeds observed actions in simulated
states, C evaluates the same candidate in simulated states with paired noise.
All branches accumulate discounted predicted rewards with soft survival. Truth
and all errors use the same observed prefix, ending at a real episode boundary.
The first predicted termination is the median (survival product <= 0.5). ADM
uses its native longest real anchor in A; --adm-one-step tests the literal
one-step conditional predictor with the same change made in B and C.
"""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from .data import load_episode, read_json
from .policies import BoundedLaplace, load_policy
from .source_models import load_dynamics, reward_bounds


def paired_actor(policy, spec, archive):
    """Return actions for [true state, simulated state] with identical noise."""
    if spec['kind'] == 'dope_onnx' and spec.get('action_mode', 'google') == 'google':
        # The original Google judge draws noise in a batch of surviving lanes.
        # A scalar reset seed cannot reconstruct that lane's draws.
        noise = archive['action_noise']
        return lambda states, t: policy.act_with_noise(states, np.broadcast_to(noise[t], (2, noise.shape[-1])))
    if isinstance(policy, BoundedLaplace):
        seed = archive['policy_seed'].tolist()
        streams = [np.random.default_rng(seed) for _ in range(2)]
        return lambda states, t: policy.sample(states, streams)
    if spec['kind'] == 'am10_bundle' and read_json(spec['path'])['kind'] != 'deterministic':
        raise ValueError('stochastic AM10 bundles require judge action-noise replay')
    return lambda states, t: policy(states)


@torch.inference_mode()
def infer_steps(model, actor, ep, *, prefix_steps, steps, device):
    """Advance three independent history lanes in one model call per time step."""
    obs, actions = (torch.as_tensor(x, dtype=torch.float32, device=device) for x in (ep.obs, ep.actions))
    state = obs[0].expand(3, -1)
    memory = model.reset(state)
    predictions = []
    for t in range(prefix_steps + steps):
        observed = ep.obs[t]
        generated = state[2].cpu().numpy()
        # A nonfinite simulated state is already a failed lane. Keep the real
        # action replay and other independent lanes evaluable after that step.
        inputs = np.stack([observed, generated if np.isfinite(generated).all() else observed])
        replay, closed = actor(inputs, t)
        if not np.allclose(replay, ep.actions[t], rtol=1e-4, atol=1e-5):
            raise ValueError(f'candidate action does not replay on recorded state at step {t + 1}')
        if t < prefix_steps:
            state = obs[t].expand(3, -1)
            action = actions[t].expand(3, -1)
            _, _, _, memory = model.step(state, action, memory)
            state = obs[t + 1].expand(3, -1)
            continue
        state = torch.cat([obs[t:t+1], state[1:]])
        action = torch.stack([actions[t], actions[t], torch.as_tensor(closed, device=device, dtype=state.dtype)])
        state, reward, survival, memory = model.step(state, action, memory)
        predictions.append(torch.cat([state, action, reward[:, None], survival[:, None]], dim=1))
    return torch.stack(predictions).cpu().numpy().astype(np.float64)


def prefix_rows(predictions, ep, horizons, prefix_steps, gamma, bounds=None):
    steps, _, _ = predictions.shape
    ix = slice(prefix_steps, prefix_steps + steps)
    d, a = ep.obs.shape[1], ep.actions.shape[1]
    valid = np.ones(steps, bool) if ep.next_valid is None else ep.next_valid[ix]
    term = ep.terminated[ix]
    rewards = ep.rewards[ix].astype(np.float64)
    discounts = gamma ** np.arange(steps)
    truth = (discounts * rewards).cumsum()
    mass = discounts.cumsum()
    for lane, mode in enumerate('ABC'):
        pred = predictions[:, lane]
        finite = np.isfinite(pred).all(axis=1)
        failures = np.flatnonzero(~finite)
        first_bad = int(failures[0] + 1) if len(failures) else None
        # Null out any affected prefix below; avoid propagating NaNs while
        # computing vectorized cumulative diagnostics for earlier valid rows.
        pred = np.where(finite[:, None], pred, 0.)
        state, action, reward, survival = np.split(pred, [d, d + a, d + a + 1], axis=1)
        reward, survival = reward[:, 0], survival[:, 0]
        if bounds is not None:
            lower, upper = bounds
            oob = np.flatnonzero(finite & ((reward < lower) | (reward > upper)))
        alive = survival.cumprod()
        median_end = np.flatnonzero(alive <= .5)
        predicted_end = int(median_end[0] + 1) if len(median_end) else None
        predicted = (discounts * np.r_[1., alive[:-1]] * reward).cumsum()
        state_sse = np.where(valid[:, None], (state - ep.next_obs[ix]) ** 2, 0.).cumsum(axis=0)
        action_sse = ((action - ep.actions[ix]) ** 2).mean(axis=1).cumsum()
        reward_ae = np.abs(reward - rewards).cumsum()
        survival_ae = np.abs(survival - (~term)).cumsum()
        counts = valid.cumsum()
        for horizon in horizons:
            n = min(horizon, steps)
            i = n - 1
            bad = first_bad if first_bad is not None and first_bad <= n else None
            row = dict(mode=mode, horizon=horizon, observed_steps=n, prefix_steps=prefix_steps,
                       gamma=gamma, true_return=float(truth[i]), first_nonfinite_step=bad,
                       return_scope='paired_observed_prefix', complete_horizon=(n == horizon),
                       true_termination_step=n if term[i] else None,
                       truncated=bool(ep.truncated[prefix_steps+i]), state_count=int(counts[i]))
            state_mse = state_sse[i] / counts[i] if counts[i] and bad is None else None
            row.update(pred_return=float(predicted[i]) if bad is None else None,
                       state_rmse_by_dim=np.sqrt(state_mse).tolist() if state_mse is not None else None,
                       state_rmse=float(np.sqrt(state_mse.mean())) if state_mse is not None else None,
                       action_rmse=float(np.sqrt(action_sse[i] / n)) if bad is None else None,
                       reward_mae=float(reward_ae[i] / n) if bad is None else None,
                       survival_mae=float(survival_ae[i] / n) if bad is None else None,
                       pred_termination_step=predicted_end if predicted_end is not None and
                       predicted_end <= n and (bad is None or predicted_end < bad) else None)
            if bounds is not None:
                row.update(first_reward_oob_step=int(oob[0]+1) if len(oob) and oob[0] < n else None,
                           return_oob=bool(predicted[i] < lower*mass[i] or predicted[i] > upper*mass[i])
                           if bad is None else None)
            yield row


def run(args):
    catalog = read_json(args.catalog)
    settings = catalog['settings']
    model, cfg, fit_seed = load_dynamics(args.dynamics, settings, args.device, include_seed=True)
    if args.model_seed is not None and args.model_seed != fit_seed:
        raise ValueError(f'expected model seed {args.model_seed}, checkpoint records {fit_seed}')
    # The DOPE campaign indexed each ranking with its model fit seed. Legacy
    # DMC score files have no seed key; retain the fit seed as provenance.
    if 'dope_protocol' in settings and fit_seed is None:
        raise ValueError('DOPE checkpoint does not record its training seed')
    archive_seed = fit_seed if 'dope_protocol' in settings else args.model_seed
    span = cfg['span']
    if args.adm_one_step:
        if cfg['method'] not in ('adm', 'adm-v2'):
            raise ValueError('--adm-one-step requires an ADM-family checkpoint')
        model.span = 1
    limit = settings['horizon'] - args.prefix_steps
    if not 0 <= args.prefix_steps < settings['horizon']:
        raise ValueError('prefix must leave at least one scored transition')
    horizons = sorted(set(args.horizons or [h for h in (1, 10, 50, 100, limit) if h <= limit]))
    if horizons[0] < 1 or horizons[-1] > limit:
        raise ValueError('horizons must fit the remaining catalog horizon')
    candidates = args.policies or sorted(p.name for p in args.traces.iterdir()
                                         if p.is_dir() and p.name in catalog['policies'])
    if not candidates:
        raise ValueError('no candidate trajectories in the given directory')
    protocol = settings.get('dope_protocol', 'deterministic')
    base = cfg['method']
    if 'dope_protocol' not in settings or base.startswith('adm'):
        base += f'-L{span}'
    label = args.model_label or base + ('-onestep' if args.adm_one_step else '')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with TemporaryDirectory(dir=args.out.parent) as tmp:
        staged = Path(tmp) / 'rows.jsonl'
        with staged.open('w', encoding='utf-8') as stream:
            for name in candidates:
                spec = catalog['policies'][name]['policy']
                policy = load_policy(spec)
                paths = sorted((args.traces / name).glob('episode_*.npz'))
                if not paths:
                    raise ValueError(f'no judge trajectories for {name}')
                for path in paths:
                    ep = load_episode(path, settings['horizon'])
                    steps = min(horizons[-1], len(ep.rewards) - args.prefix_steps)
                    if steps <= 0:
                        raise ValueError(f'{path} has no scored steps after the requested warm-up')
                    with np.load(path, allow_pickle=False) as raw:
                        actual_protocol = 'bounded_laplace' if isinstance(policy, BoundedLaplace) else protocol
                        if str(raw['candidate'].item()) != name:
                            raise ValueError(f'{path} belongs to another candidate')
                        for field, expected in (('task', settings['task']), ('request', args.request),
                                                ('action_mode', actual_protocol), ('protocol', actual_protocol),
                                                ('dope_protocol', actual_protocol)):
                            if field in raw and raw[field].item() != expected:
                                raise ValueError(f'{path}: {field} disagrees with {expected!r}')
                        actor = paired_actor(policy, spec, raw)
                        key = dict(benchmark='DOPE' if 'dope_protocol' in settings else 'DMC',
                                   protocol=actual_protocol, task=settings['task'], split=args.split,
                                   request=args.request, reference=args.reference, policy=name,
                                   episode=int(raw['requested_reset']), model=label, model_seed=archive_seed,
                                   checkpoint_seed=fit_seed,
                                   actual_reset=int(raw['actual_reset']) if 'actual_reset' in raw else None,
                                   rollout_span=getattr(model, 'span', 1))
                    pred = infer_steps(model, actor, ep, prefix_steps=args.prefix_steps, steps=steps, device=args.device)
                    for row in prefix_rows(pred, ep, horizons, args.prefix_steps, settings['gamma'],
                                           reward_bounds(settings['task'])):
                        stream.write(json.dumps({**key, **row}, allow_nan=False) + '\n')
                        count += 1
        staged.replace(args.out)
    return count


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--catalog', required=True, type=Path)
    p.add_argument('--dynamics', required=True, type=Path)
    p.add_argument('--traces', required=True, type=Path, help='judge directory containing candidate/episode_*.npz')
    p.add_argument('--out', required=True, type=Path, help='JSONL result for one request and one checkpoint')
    p.add_argument('--request', required=True)
    p.add_argument('--split', required=True, help='exact archive split, e.g. development or medium-expert-v2')
    p.add_argument('--reference', default='original')
    p.add_argument('--model-seed', type=int, help='check the expected training seed; DOPE reads it from the checkpoint')
    p.add_argument('--model-label', help='unique model label when comparing multiple training seeds')
    p.add_argument('--policies', nargs='+')
    p.add_argument('--horizons', nargs='+', type=int, help='transition counts after the optional prefix')
    p.add_argument('--prefix-steps', type=int, default=0, help='use this many real candidate steps for shared warm-up')
    p.add_argument('--adm-one-step', action='store_true', help='use the latest anchor in all three ADM lanes')
    p.add_argument('--device', default='cpu')
    count = run(p.parse_args())
    print(f'wrote {count} paired-prefix rows')


if __name__ == '__main__':
    main()
