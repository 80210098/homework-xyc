"""Offline binary choice training and prediction for the pinned Laya checkpoint."""
import argparse
import hashlib
import json
import os
import platform
import time
from pathlib import Path

os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'

import numpy as np
import torch
from laya.train import (TrainConfig, calibration_records, encode_state, load_checkpoint,
                        make_item, to_internal, train_model)
from safetensors.torch import load_file, save_file
from hotel import DATA, OUT, ROOT, metrics, predicted, read, report, temperature, write

BASE = ROOT / 'vendor/laya'
QUESTION = {'type':'choice','instructions':'这条酒店评论对本次入住的总体评价是？','criteria':['负向','正向']}
LIMIT, PREFIX = 512, 256


def items(tokenizer, rows, labelled=True):
    question = to_internal('sentiment', QUESTION)
    result = []
    for row in rows:
        label = int(row['label']) if labelled else 0
        if label not in (0, 1):
            raise ValueError('expected label 0 or 1')
        item, reason = make_item(tokenizer, question, [1-label,label], encode_state(tokenizer,row['review'],LIMIT), PREFIX, LIMIT)
        if reason:
            raise ValueError(reason)
        result.append(item)
    return result


def score(model, tok, batch, device):
    records = calibration_records(model,tok,batch,device,LIMIT,PREFIX,batch_size=2)
    return np.array([float(logits[1]-logits[0]) for _,logits,_,_ in records])


def checksum(tensors):
    digest = hashlib.sha256()
    for name, tensor in tensors:
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().data.cast('B'))
    return digest.hexdigest()


def head(model):
    return {key: tensor for key,tensor in model.state_dict().items() if not key.startswith('encoder.')}


def restore(model, dest):
    saved = load_file(str(dest/'head.safetensors'))
    if saved.keys() != head(model).keys():
        raise ValueError('incompatible decision head')
    model.load_state_dict(saved, strict=False)


def balanced(rows, count):
    if not count:
        return rows
    if count < 2:
        raise ValueError('sample limit must be zero or at least two')
    return [row for label in ('0','1') for row in [r for r in rows if r['label']==label][:count//2]]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['train','predict','evaluate'])
    parser.add_argument('--run', required=True)
    parser.add_argument('--train-limit',type=int,default=0)
    parser.add_argument('--valid-limit',type=int,default=0)
    parser.add_argument('--epochs',type=int,default=2)
    parser.add_argument('--grad-accum',type=int,default=1)
    parser.add_argument('--head-lr',type=float,default=1e-4)
    parser.add_argument('--input',type=Path)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--device', default='auto')
    args = parser.parse_args()
    if args.grad_accum < 1 or args.head_lr <= 0 or args.epochs < 1:
        parser.error('epochs, grad-accum and head-lr must be positive')
    dest = OUT / args.run
    if args.mode == 'train' and (dest/'head.safetensors').exists():
        parser.error('existing checkpoint: choose a new run name')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA requested but unavailable: install CUDA-enabled PyTorch and check the NVIDIA driver')
    torch.manual_seed(42)
    model,tok,_ = load_checkpoint(str(BASE))
    model.to(device)
    if args.mode in ('predict','evaluate'):
        if not args.input or not args.output:
            parser.error('predict needs --input and --output')
        restore(model,dest)
        temp = json.loads((dest/'metrics.json').read_text())['temperature']
        rows = read(args.input)
        if args.mode == 'evaluate':
            score(model,tok,items(tok,rows[:1],False),device)
            start = time.perf_counter()
            scores = np.array([score(model,tok,items(tok,[row],False),device)[0] for row in rows])
            elapsed = (time.perf_counter()-start)*1000/len(rows)
            gold = np.array([int(row['label']) for row in rows])
            report(args.output.with_suffix('.metrics.json'), dict(calibrated=metrics(scores,gold,temp),
                   uncalibrated=metrics(scores,gold), single_ms_warm=elapsed))
        else:
            scores = score(model,tok,items(tok,rows,False),device)
        write(args.output,predicted(rows,scores,temp))
        return
    dest.mkdir(parents=True,exist_ok=True)
    report(dest/'runtime.json',dict(python=platform.python_version(),torch=torch.__version__,
           device=str(device),gpu=torch.cuda.get_device_name(device) if device.type=='cuda' else None,
           cuda=torch.version.cuda,precision='float32',seed=42,
           data_manifest=json.loads((DATA/'manifest.json').read_text()),
           source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    train = items(tok,balanced(read(DATA/'train.csv'),args.train_limit))
    valid_rows = balanced(read(DATA/'valid.csv'),args.valid_limit)
    valid = items(tok,valid_rows)
    gold = np.array([int(row['label']) for row in valid_rows])
    before = checksum(model.encoder.state_dict().items())
    prior_head = checksum(head(model).items())
    history = []
    best = -1.

    def callback(epoch,loss):
        nonlocal best
        valid_scores = score(model,tok,valid,device)
        value = metrics(valid_scores,gold)['macro_f1']
        train_scores = score(model,tok,train,device)
        train_gold = np.array([int(item['target'][1]) for item in train])
        history.append(dict(epoch=epoch,loss=loss,valid_macro_f1=value,
                            train_macro_f1=metrics(train_scores,train_gold)['macro_f1'],
                            train_eval_nll=float(np.logaddexp(0,(1-2*train_gold)*train_scores).mean()),
                            valid_nll=float(np.logaddexp(0,(1-2*gold)*valid_scores).mean())))
        report(dest/'history.json',history)
        print(json.dumps(history[-1]),flush=True)
        if value > best:
            best = value
            save_file({key:tensor.detach().cpu().contiguous() for key,tensor in head(model).items()},str(dest/'head.safetensors'))
            write(dest/'valid_predictions.csv',predicted(valid_rows,valid_scores,1.))
        model.train()
        model.encoder.eval()

    config = TrainConfig(loss='soft-ce',freeze_encoder=True,epochs=args.epochs,micro_batch=2,grad_accum=args.grad_accum,head_lr=args.head_lr,
                         seed=42,amp=False,log_every=50)
    report(dest/'config.json',vars(config))
    train_model(model,tok,train,config,device,LIMIT,PREFIX,on_epoch_end=callback)
    after = checksum(model.encoder.state_dict().items())
    restore(model,dest)
    assert before == after and checksum(head(model).items()) != prior_head
    logits = score(model,tok,valid,device)
    temp = temperature(logits,gold)
    new_model,new_tok,_ = load_checkpoint(str(BASE))
    restore(new_model,dest)
    replay = score(new_model.to(device),new_tok,items(new_tok,valid_rows[:2]),device)
    np.testing.assert_allclose(replay,logits[:2],rtol=1e-5,atol=1e-5)
    report(dest/'metrics.json',dict(n_train=len(train),n_valid=len(valid),history=history,
           temperature=temp,valid=metrics(logits,gold,temp),encoder_sha256=after,head_changed=True,
           reload_max_abs_delta=float(np.max(abs(replay-logits[:2]))),snapshot='1720e3e3357cfe1e281542e223f8273b0890ca34'))


if __name__=='__main__':
    main()
