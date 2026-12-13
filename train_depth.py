"""Fit paired channels of the native Laya MLP to frozen layer summaries."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file
from sklearn.model_selection import StratifiedKFold
from torch.nn import functional as F

from decision import (BASE, DATA, OUT, checksum, head, load_checkpoint, metrics,
                      predicted, read, report, restore, temperature, write)
from depth_head import DepthScorer, combine, depth_pairs, pair_logits


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@torch.no_grad()
def fit_channels(reader, pairs, target, penalty):
    """Fit two opposite-signed GELU channels per layer using a regularized linear solve."""
    samples, depths, _, width = pairs.shape
    captured = []
    hook = reader.scorer[1].register_forward_pre_hook(lambda module, args: captured.append(args[0]))
    try:
        for batch in pairs.flatten(0, 1).split(2):
            pair_logits(reader, batch)
    finally:
        hook.remove()
    states = torch.cat(captured).reshape(samples, depths, 2, width)
    difference = (states[:, :, 1] - states[:, :, 0]).flatten(1)
    scale = difference.norm(dim=1).mean()
    design = difference / scale

    hidden, output = reader.scorer[1], reader.scorer[3]
    channels = output.weight[0].abs().argsort()[:2*depths]
    output.weight[0, channels] = 0
    # Fixed native scorer channels contribute a known offset to the training target.
    def score():
        values = reader.scorer[1:](states).squeeze(-1)
        return (values[:, :, 1] - values[:, :, 0]).mean(1)

    base = score()
    gram = design @ design.T
    gram.diagonal().add_(penalty)
    dual = torch.linalg.solve(gram, target - base)
    coefficients = design.T @ dual
    slopes = coefficients.reshape(depths, width) * (depths / (2 * scale))

    # Each pair is active around its own layer's anchor, with a common gate
    # that cancels in the signed difference. GELU is nearly linear above +20.
    centers = states.mean(dim=(0, 2))
    gate_margin = 20.
    eye = torch.eye(depths, device=pairs.device)
    gates = torch.linalg.lstsq(centers, 2*gate_margin*eye).solution.T
    offsets = (centers * slopes).sum(1, keepdim=True)
    signs = pairs.new_tensor([-1., 1.])
    hidden.weight[channels] = (gates[:, None] + signs[None, :, None]*slopes[:, None]).reshape(-1, width)
    hidden.bias[channels] = (-gate_margin - signs[None, :]*offsets).flatten()
    output.weight[0, channels] = signs.repeat(depths)
    actual = score()
    ideal = base + design @ coefficients
    return dict(channels=channels.tolist(), training_mse_before=float(F.mse_loss(base, target)),
                training_mse_after=float(F.mse_loss(actual, target)),
                max_abs_fit_residual=float((actual-ideal).abs().max()))


def calibration(components, gold, config):
    # Fit temperatures and cutoff using the validation split only.
    params = dict(config)
    params['depth_temperature'] = temperature(components[:, 1] + params['target_center'], gold)
    params['threshold'] = 0.
    raw = combine(components, params)
    # Use a fixed grid; if several cutoffs tie prefer the one nearest zero.
    thresholds = sorted((i/40 for i in range(-24,25)), key=abs)
    def objective(t):
        tn, fp, fn, tp = np.bincount(2*gold + (raw > t), minlength=4)
        return tn/(2*tn+fn+fp) + tp/(2*tp+fn+fp)
    params['threshold'] = max(thresholds, key=objective)
    params['temperature'] = temperature(raw-params['threshold'], gold)
    return params


def crossfit(components, gold, config):
    checks = []
    for seed in (17, 42, 101):
        out = np.empty(len(gold))
        cuts = []
        for fit, held in StratifiedKFold(5, shuffle=True, random_state=seed).split(components, gold):
            params = calibration(components[fit], gold[fit], config)
            out[held] = combine(components[held], params) / params['temperature']
            cuts.append(params['threshold'])
        checks.append(dict(seed=seed, thresholds=cuts, metrics=metrics(out, gold)))
    return checks


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True)
    parser.add_argument('--source', default='gpu_opening')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    source, dest = OUT/args.source, OUT/args.run
    if dest.exists():
        parser.error('choose a new run name')
    source_metrics = json.loads((source/'metrics.json').read_text(encoding='utf-8'))
    if source_metrics.get('excerpt_kind') != 'opening' or 'depths' in source_metrics:
        parser.error('start from a full-review plus opening checkpoint')
    if source_metrics.get('features','last') != 'last' or source_metrics.get('pool_markers'):
        parser.error('start from standard last-layer encoder outputs')
    torch.set_num_threads(1)
    dev = torch.device(args.device)
    train_rows = read(DATA/'train.csv')
    valid_rows = read(DATA/'valid.csv')
    gold = np.array([int(r['label']) for r in valid_rows])
    config = dict(depths=[6,12,16,20,22], prompts=source_metrics['prompts'],
                  excerpt_kind='opening', excerpt_weight=source_metrics['excerpt_weight'],
                  amplitude=300., depth_weight=.6, target_center=.15,
                  main_temperature=source_metrics['temperature'])
    model, tok, _ = load_checkpoint(str(BASE))
    restore(model, source)
    model.to(dev).eval().requires_grad_(False)
    encoder_sha = checksum(model.encoder.state_dict().items())
    if encoder_sha != source_metrics['encoder_sha256']:
        raise ValueError('source head expects a different frozen encoder')
    before = checksum(head(model).items())
    dest.mkdir()
    trainer = DepthScorer(model, tok, dev, config)
    x = trainer.training_features(train_rows)
    center = x.mean(0)
    width = center.shape[1]
    random = torch.randn(center.shape, generator=torch.Generator().manual_seed(args.seed)).to(dev)
    anchors = F.normalize(random, dim=1) * math.sqrt(width) * 150.
    target = torch.tensor([2*int(r['label'])-1 for r in train_rows], device=dev, dtype=x.dtype)
    pairs = depth_pairs(x, center, anchors, config['amplitude'])
    fit = fit_channels(trainer.reader, pairs, target-config['target_center'], .3)
    print('Head fit', fit, flush=True)
    if checksum(model.encoder.state_dict().items()) != encoder_sha or checksum(head(model).items()) == before:
        raise RuntimeError('encoder/head verification failed')
    save_file({k:t.cpu().contiguous() for k,t in head(model).items()}, str(dest/'head.safetensors'))
    save_file(dict(center=center.cpu(), anchors=anchors.cpu()), str(dest/'pooling.safetensors'))
    report(dest/'config.json', dict(source=args.source, seed=args.seed, penalty=.3, anchor_scale=150.,
           source_head_sha256=sha(source/'head.safetensors'), encoder_sha256=encoder_sha,
           data_sha256={s:sha(DATA/f'{s}.csv') for s in ('train','valid')}, fit=fit,
           torch=str(torch.__version__), device=str(dev), **config))
    del trainer, model, tok, x, pairs
    # Reload the original unmodified model and the saved native scorer. The same
    # entry point supplies both validation scores and deployment predictions.
    model, tok, _ = load_checkpoint(str(BASE))
    restore(model, dest)
    model.to(dev).eval()
    scorer = DepthScorer(model, tok, dev, config, dest)
    values = []
    for i,row in enumerate(valid_rows):
        values.append(scorer.components(row))
        if (i+1)%300 == 0:
            print('Validated', i+1, '/', len(valid_rows), flush=True)
    values = torch.stack(values).cpu().numpy().astype(np.float64)
    if not np.isfinite(values).all():
        raise ValueError('nonfinite validation logits')
    params = calibration(values, gold, config)
    margins = combine(values, params)
    temp = params['temperature']
    result = dict(**params, n_train=len(train_rows), n_valid=len(valid_rows), encoder_sha256=encoder_sha,
                  head_sha256=sha(dest/'head.safetensors'), pooling_sha256=sha(dest/'pooling.safetensors'),
                  valid=metrics(margins,gold,temp), uncalibrated=metrics(margins,gold),
                  crossfit_calibration=crossfit(values,gold,config))
    write(dest/'valid_predictions.csv', predicted(valid_rows,margins,temp))
    report(dest/'metrics.json', result)
    print('Validation', result['valid'], 'threshold', params['threshold'], flush=True)


if __name__ == '__main__':
    main()
