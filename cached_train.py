"""Train the native Laya head using reusable outputs of its frozen encoder."""
import argparse
import hashlib
import json
import math
import os
import platform
import random
import tempfile
from pathlib import Path
from types import SimpleNamespace

from decision import (BASE, DATA, FEATURES, LIMIT, OUT, PREFIX, QUESTIONS, balanced, checksum, configure_features, configure_pool, inject_summary, head, items,
                      load_checkpoint, metrics, predicted, read, report, restore, score_rows,
                      temperature, write)

import numpy as np
import torch
from laya.train import collate_items, encode_item
from safetensors.torch import save_file
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn


class CachedEncoder(torch.nn.Module):
    def forward(self, input_ids, attention_mask):
        return SimpleNamespace(last_hidden_state=input_ids)


class Features:
    def __init__(self, model, tok, examples, encoder_digest, device, host_cache=False, pool_markers=False):
        encoded = [encode_item(tok, ex, LIMIT, PREFIX) for ex in examples]
        lengths = [len(ex['ids']) for ex in encoded]
        offsets = np.cumsum([0, *lengths])
        width = model.encoder.config.hidden_size
        digest = hashlib.sha256(encoder_digest.encode())
        hardware = torch.cuda.get_device_name(device) if device.type == 'cuda' else platform.processor()
        digest.update(str(('fp32-v1', str(torch.__version__), str(device), hardware, torch.get_float32_matmul_precision())).encode())
        for ex in encoded:
            digest.update(np.asarray([len(ex['ids']), *ex['ids']], dtype='<i4').tobytes())
        cache = BASE.parent / 'features' / (digest.hexdigest() + '.npy')
        cache.parent.mkdir(exist_ok=True)
        if not cache.exists():
            with tempfile.NamedTemporaryFile(dir=cache.parent, suffix='.npy', delete=False) as tmp:
                pending = Path(tmp.name)
            try:
                array = np.lib.format.open_memmap(pending, mode='w+', dtype=np.float32, shape=(int(offsets[-1]), width))
                order = sorted(range(len(encoded)), key=lengths.__getitem__)
                try:
                    with torch.no_grad():
                        for start in range(0, len(order), 2):
                            ids = order[start:start+2]
                            b = collate_items([[encoded[i] for i in ids]], tok.pad_token_id)
                            h = model.encoder(input_ids=b['input_ids'].to(device),
                                              attention_mask=b['attention_mask'].to(device)).last_hidden_state.cpu().numpy()
                            for i, row in zip(ids, h):
                                array[offsets[i]:offsets[i+1]] = row[:lengths[i]]
                            if start % 1000 == 0:
                                print('Encoding', start, '/', len(encoded), flush=True)
                    array.flush()
                finally:
                    del array
                os.replace(pending, cache)
            finally:
                pending.unlink(missing_ok=True)
        array = np.load(cache, mmap_mode='c')
        assert array.shape == (offsets[-1], width)
        self.states = torch.from_numpy(array).to('cpu' if host_cache else device).split(lengths)
        self.summaries = None
        if pool_markers:
            pooled = []
            for example, state in zip(encoded, self.states, strict=True):
                ids = np.asarray(example['ids'])
                select = (np.cumsum(ids == tok.sep_token_id) >= 2) & (ids != tok.sep_token_id)
                pooled.append(state[select].mean(0) if select.any() else torch.zeros_like(state[0]))
            self.summaries = torch.stack(pooled).to(device)
        self.markers = torch.tensor([ex['markers'] for ex in encoded], device=device)
        self.types = torch.tensor([ex['qtype'] for ex in encoded], device=device)
        self.labels = torch.tensor([int(np.argmax(ex['target']) >= len(ex['target'])//2) for ex in encoded], device=device)
        self.positions = torch.arange(max(lengths), device=device)
        self.lengths = torch.tensor(lengths, device=device)
        self.device = device

    def forward(self, model, indices):
        states = torch.nn.utils.rnn.pad_sequence([self.states[i] for i in indices], batch_first=True).to(self.device)
        ix = torch.as_tensor(indices, device=self.device)
        mask = self.positions[:states.size(1)] < self.lengths[ix, None]
        markers = self.markers[ix]
        if self.summaries is not None:
            states = inject_summary(states, mask, markers, self.summaries[ix])
        logits, _ = model(states, mask, markers, torch.ones_like(markers, dtype=torch.bool), self.types[ix])
        if logits.shape[1] > 2:
            # Supervise only the two known labels. Sum the probabilities of the
            # alternative descriptions inside each class before cross-entropy.
            logits = logits.unflatten(1,(2,-1)).logsumexp(-1)
        return logits, self.labels[ix]

    @torch.no_grad()
    def evaluate(self, model, indices):
        model.eval()
        results = []
        for start in range(0, len(indices), 2):
            logits, _ = self.forward(model, indices[start:start+2])
            results.append(logits[:, 1] - logits[:, 0])
        return torch.cat(results).cpu().numpy()


def evaluate_views(model, views, prompts, indices):
    margins = []
    for view, prompt in zip(views, prompts, strict=True):
        margin = view.evaluate(model, indices)
        margins.append(-margin if prompt.endswith('_flip') else margin)
    return np.mean(margins, axis=0)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', required=True)
    p.add_argument('--epochs', type=int, default=8)
    p.add_argument('--stop-after', type=int, help='Stop at a fixed epoch while keeping the full cosine schedule')
    p.add_argument('--head-lr', type=float, default=1e-4)
    p.add_argument('--grad-accum', type=int, default=1)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--prompt', choices=QUESTIONS, default='original')
    p.add_argument('--features', choices=FEATURES, default='last')
    p.add_argument('--pool-markers', action='store_true', help='Add signed mean review features to the two native option slots')
    p.add_argument('--second-prompt', choices=QUESTIONS, help='Train one head on alternating views and average both logits at inference')
    p.add_argument('--init-run', help='Initialize from a saved native head on the same training split')
    p.add_argument('--label-smoothing', type=float, default=0.)
    p.add_argument('--agreement-weights', type=Path,
                   help='Optional training-only out-of-fold agreement scores for weighting the original labels')
    p.add_argument('--balance-loss', action='store_true',
                   help='Weight samples by inverse square root of training class frequency')
    p.add_argument('--ema-decay', type=float, default=0.,
                   help='Evaluate an exponential moving average of the native head after optimizer updates')
    p.add_argument('--device', default='cuda')
    p.add_argument('--train-limit', type=int, default=0)
    p.add_argument('--valid-limit', type=int, default=0)
    p.add_argument('--train-metrics', action='store_true', help='Score all training rows after each epoch')
    args = p.parse_args()
    if args.pool_markers and any(len(QUESTIONS[q]['criteria']) != 2 for q in (args.prompt,args.second_prompt) if q):
        p.error('pool-markers expects exactly two option slots')
    if min(args.grad_accum, args.epochs, args.head_lr) <= 0:
        p.error('epochs, head-lr and grad-accum must be positive')
    if args.stop_after is not None and not 1 <= args.stop_after <= args.epochs:
        p.error('stop-after must be between one and epochs')
    if not 0 <= args.ema_decay < 1:
        p.error('ema-decay must be in [0, 1)')
    if not 0 <= args.label_smoothing < 1 or args.second_prompt == args.prompt:
        p.error('smoothing must be in [0, 1) and a second prompt must be distinct')
    dest = OUT / args.run
    dest.mkdir(parents=True, exist_ok=True)
    if any((dest / name).exists() for name in ('head.safetensors', 'config.json')):
        p.error('choose a fresh run directory')
    device = torch.device(args.device)
    model, tok, _ = load_checkpoint(str(BASE))
    configure_features(model, args.features)
    model.to(device).eval()
    model.encoder.requires_grad_(False)
    before = checksum(model.encoder.state_dict().items())
    if args.init_run:
        restore(model, OUT/args.init_run)
    initial_head = checksum(head(model).items())
    train_rows = balanced(read(DATA/'train.csv'), args.train_limit)
    valid_rows = balanced(read(DATA/'valid.csv'), args.valid_limit)
    train_ids = list(range(len(train_rows)))
    valid_ids = list(range(len(train_rows), len(train_rows) + len(valid_rows)))
    train_y = np.asarray([int(r['label']) for r in train_rows])
    gold = np.asarray([int(r['label']) for r in valid_rows])
    weights = np.ones(2)
    if args.balance_loss:
        counts = np.bincount(train_y, minlength=2)
        if not counts.all():
            p.error('balanced loss requires both classes in the training set')
        weights = 1 / np.sqrt(counts)
        weights /= np.average(weights, weights=counts)
    class_weights = torch.tensor(weights, device=device, dtype=torch.float32)
    row_weights = None
    if args.agreement_weights:
        data = json.loads(args.agreement_weights.read_text(encoding='utf-8'))
        if args.train_limit or data['train_sha256'] != hashlib.sha256((DATA/'train.csv').read_bytes()).hexdigest():
            p.error('agreement weights require the same full training split')
        prob = np.asarray(data['confidence'])
        if prob.shape != (len(train_ids),) or not np.all((prob >= 0) & (prob <= 1)):
            p.error('invalid training agreement scores')
        weight = .25 + prob**2
        for cls in (0, 1):
            weight[train_y == cls] /= weight[train_y == cls].mean()
        row_weights = torch.tensor(weight, dtype=torch.float32, device=device)
    prompts = [args.prompt] + ([args.second_prompt] if args.second_prompt else [])
    config = dict(vars(args), agreement_weights=str(args.agreement_weights) if args.agreement_weights else None)
    report(dest/'config.json', dict(**config, micro_batch=2, max_tokens=LIMIT,
           freeze_encoder=True, loss='cross_entropy', optimizer='AdamW', weight_decay=.01,
           min_lr=1e-6, class_weights=weights.tolist(), snapshot='1720e3e3357cfe1e281542e223f8273b0890ca34'))
    report(dest/'runtime.json', dict(python=platform.python_version(), torch=torch.__version__,
           gpu=torch.cuda.get_device_name(device) if device.type=='cuda' else None,
           cuda=torch.version.cuda, data_sha256={s:hashlib.sha256((DATA/f'{s}.csv').read_bytes()).hexdigest()
           for s in ('train','valid')}))
    cache_key = before if args.features == 'last' else before + args.features
    views = [Features(model, tok, items(tok, train_rows + valid_rows, prompt=prompt), cache_key,
                      device, host_cache=len(prompts)>1, pool_markers=args.pool_markers) for prompt in prompts]
    encoder = model.encoder
    model.encoder = CachedEncoder()
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(args.ema_decay)) if args.ema_decay else None
    candidate = ema.module if ema is not None else model
    params = list(model.parameters())
    optimizer = torch.optim.AdamW(params, lr=args.head_lr, weight_decay=.01, fused=device.type=='cuda')
    steps = math.ceil(len(train_ids)/2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=math.ceil(steps/args.grad_accum)*args.epochs, eta_min=1e-6)
    history, best = [], -1
    torch.manual_seed(args.seed)
    for epoch in range(args.stop_after or args.epochs):
        order = train_ids.copy()
        random.Random(args.seed + epoch).shuffle(order)
        model.train()
        losses = torch.zeros((), device=device)
        for start in range(0, len(order), 2):
            step = start//2
            group_steps = min(args.grad_accum, steps - (step//args.grad_accum)*args.grad_accum)
            view_index = (step+epoch) % len(views)
            features = views[view_index]
            indices = order[start:start+2]
            logits, labels = features.forward(model, indices)
            losses_per_row = torch.nn.functional.cross_entropy(
                logits.float(), labels, reduction='none', label_smoothing=args.label_smoothing)
            classes = 1-labels if prompts[view_index].endswith('_flip') else labels
            weighted_loss = class_weights[classes] * losses_per_row
            if row_weights is not None:
                weighted_loss = weighted_loss * row_weights[indices]
            loss = weighted_loss.mean()
            (loss/group_steps).backward()
            losses += loss.detach()
            if (step+1) % args.grad_accum == 0 or step+1 == steps:
                torch.nn.utils.clip_grad_norm_(params, 1.)
                optimizer.step()
                if ema is not None:
                    ema.update_parameters(model)
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            if (step+1) % 500 == 0:
                print(f'Epoch {epoch+1} step {step+1}/{steps} loss {loss.item():.4f}',flush=True)
        scores = evaluate_views(candidate, views, prompts, valid_ids)
        value = metrics(scores, gold)['macro_f1']
        entry = dict(epoch=epoch+1, loss=losses.item()/steps, valid_macro_f1=value,
                     valid_nll=float(np.logaddexp(0,(1-2*gold)*scores).mean()))
        if args.train_metrics:
            train_scores = evaluate_views(candidate, views, prompts, train_ids)
            entry.update(train_macro_f1=metrics(train_scores, train_y)['macro_f1'],
                         train_eval_nll=float(np.logaddexp(0,(1-2*train_y)*train_scores).mean()))
        history.append(entry)
        report(dest/'history.json',history)
        print(json.dumps(entry),flush=True)
        keep = epoch+1 == args.stop_after if args.stop_after else value > best
        if keep:
            best = value
            save_file({k:t.detach().cpu().contiguous() for k,t in head(candidate).items()},str(dest/'head.safetensors'))
    restore(model,dest)
    cached_scores = evaluate_views(model, views, prompts, valid_ids)
    del features, views
    model.encoder = encoder
    assert checksum(encoder.state_dict().items()) == before
    assert checksum(head(model).items()) != initial_head
    # Verify and calibrate the saved head via the regular deployment path on the entire validation split.
    del model, encoder, optimizer, scheduler, params, ema, candidate
    model, tok, _ = load_checkpoint(str(BASE))
    configure_features(model, args.features)
    if args.pool_markers:
        configure_pool(model, tok)
    restore(model, dest)
    scores = score_rows(model.to(device), tok, valid_rows, device, prompts)
    temp = temperature(scores, gold)
    check = float(np.max(abs(cached_scores-scores)))
    np.testing.assert_allclose(cached_scores,scores,rtol=1e-3,atol=5e-3)
    write(dest/'valid_predictions.csv',predicted(valid_rows,scores,temp))
    report(dest/'metrics.json',dict(n_train=len(train_ids),n_valid=len(valid_ids), history=history,
           temperature=temp, prompts=prompts, features=args.features, pool_markers=args.pool_markers,
           valid=metrics(scores,gold,temp), uncalibrated=metrics(scores,gold),
           best_epoch=args.stop_after or max(history,key=lambda e:e['valid_macro_f1'])['epoch'],
           cached_vs_reloaded_max_abs_delta=check, encoder_sha256=before, head_changed=True))
    print('Reloaded validation macro F1', metrics(scores,gold,temp)['macro_f1'],flush=True)


if __name__ == '__main__':
    main()
