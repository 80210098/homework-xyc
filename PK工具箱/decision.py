"""Offline binary choice training and prediction for the pinned Laya checkpoint."""
import argparse
import hashlib
import json
import os
import platform
import re
import time
import unicodedata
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
QUESTIONS = {
    'original': QUESTION,
    'guest': {'type': 'choice', 'instructions': '根据住客的整条酒店评论，住客对这次入住总体满意吗？',
              'criteria': ['差评：住客总体不满意，有抱怨、失望或不推荐的意思。',
                           '好评：住客总体满意，有肯定、推荐或愿意再住的意思。']},
    'summary': {'type': 'choice', 'instructions': 'What is the overall sentiment expressed by the hotel guest?',
                'criteria': ['Negative. The guest was disappointed with the stay.',
                             'Positive. The guest was satisfied with the stay.']},
    'focus': {'type': 'choice', 'instructions': '阅读住客点评。综合优缺点和再住意愿，这次入住的总体评价如何？',
              'criteria': ['负面评价：总体不满意。', '正面评价：总体满意。']},
}
QUESTIONS['rating'] = {'type': 'choice', 'instructions': '这位住客对酒店的整体评价更接近好评还是差评？请结合整段评论判断。',
                       'criteria': ['差评，整体体验不佳。', '好评，整体体验不错。']}
QUESTIONS['dissatisfied_flip'] = {
    'type': 'noul', 'instructions': '以下陈述是否符合整条评论的意思？住客对本次入住总体不满意。',
    'labels': {'false':'否','true':'是'},
    'criteria': {'false':'总体评价偏正面，即使提到不足。', 'true':'总体评价偏负面，即使提到优点。'},
}
QUESTIONS['mixed'] = {
    'type':'choice', 'instructions':'阅读完整的酒店点评，选择最接近住客总体态度的描述。',
    'criteria':['差评：主要是投诉、失望，或明确表示不愿再住。', '差评：有值得肯定之处，但整体不满意。',
                '好评：提到一些不足，但总体认可这次入住。', '好评：主要是赞扬、满意，或明确愿意再住。'],
}
for _prompt in ('guest', 'rating', 'mixed'):
    QUESTIONS[_prompt + '_flip'] = dict(QUESTIONS[_prompt], criteria=QUESTIONS[_prompt]['criteria'][::-1])
LIMIT, PREFIX = 512, 256
FEATURES = ('last', 'layer_mean')
DATE_TAG = r'\s*\d{4}年\d{1,2}月\d{1,2}日\s*[:：]'
HOTEL_REPLY = re.compile(r'(?:宾馆|酒店)反馈' + DATE_TAG + r'.*?(?=补充点评' + DATE_TAG + r'|\Z)', re.S)


def guest_review(text):
    text = unicodedata.normalize('NFKC', text)
    review = HOTEL_REPLY.sub(' ', text.partition('免费注册网站导航')[0]).strip()
    return review or text


SUMMARY_CUE = re.compile(r'总体|总的来|整体|总之|综上|总评|推荐|下次|再住|再来|值得|满意|失望|虽然|但是|不过')
VERDICT_CUE = re.compile(r'总体|总的来|总之|整体|综上|总评|下一?次|再.{0,2}住|再来|推荐|满意|失望|不值|物有所值|物超所值')


def verdict_excerpt(text):
    clauses = [c.strip() for c in re.split(r'(?<=[。.!！？?；;，,])|[\r\n]+',text) if c.strip()]
    selected = [c for c in clauses if VERDICT_CUE.search(c)]
    return ''.join(selected[-3:]) if len(clauses)>1 and selected else text


def opening_excerpt(text):
    if len(text) < 65:
        return text
    target = max(44,min(125,len(text)//2))
    boundaries = [m.end() for m in re.finditer(r'[。!！?？;；，,\n]',text)
                  if 15 <= m.end() <= len(text)-15]
    if not boundaries or len(text) <= target+12:
        return text
    sections = min(4,max(2,round(len(text)/target)))
    for i in range(1,sections):
        midpoint = round(i*len(text)/sections)
        cut = min(boundaries,key=lambda pos:abs(pos-midpoint))
        if abs(cut-midpoint) <= .4*target:
            return text[:cut]
    return text


EXCERPTS = {'verdict': verdict_excerpt, 'opening': opening_excerpt}


def review_summary(text):
    """Preserve the opening, explicit opinions and ending of longer reviews in original order."""
    clauses = [s for s in re.split(r'(?<=[。！？!?；;])|[\r\n]+', text) if s.strip()]
    if len(clauses) <= 6:
        return text
    opinions = [i for i in range(1, len(clauses)-2) if SUMMARY_CUE.search(clauses[i])]
    keep = sorted({0, 1, *opinions[-4:], len(clauses)-2, len(clauses)-1})
    return ' '.join(clauses[i] for i in keep)


def focus_review(text):
    """Repeat a few verbatim assessment clauses up front; the reviewer supplies every word."""
    clauses = [s.strip() for s in re.split(r'[。！？!?;；,，\r\n]+', text) if s.strip()]
    if len(clauses) < 3:
        return text
    selected = [s for s in clauses if SUMMARY_CUE.search(s)]
    if not selected:
        return text
    return '住客评价摘句：' + '；'.join(selected[-3:])[:100] + '。点评全文：' + text


def items(tokenizer, rows, labelled=True, prompt='original'):
    question = to_internal('sentiment', QUESTIONS[prompt])
    result = []
    for row in rows:
        label = int(row['label']) if labelled else 0
        if label not in (0, 1):
            raise ValueError('expected label 0 or 1')
        review = row['review'] if prompt == 'original' else guest_review(row['review'])
        if prompt == 'summary':
            review = review_summary(review)
        elif prompt == 'focus':
            review = focus_review(review)
        slot = 1-label if prompt.endswith('_flip') else label
        per_class = len(QUESTIONS[prompt]['criteria'])//2
        target = [(1-slot)/per_class]*per_class + [slot/per_class]*per_class
        item, reason = make_item(tokenizer, question, target, encode_state(tokenizer,review,LIMIT), PREFIX, LIMIT)
        if reason:
            raise ValueError(reason)
        result.append(item)
    return result


def score(model, tok, batch, device):
    records = calibration_records(model,tok,batch,device,LIMIT,PREFIX,batch_size=2)
    margins = []
    for _,logits,_,_ in records:
        if len(logits) == 2:
            margins.append(float(logits[1]-logits[0]))
        else:
            first,second = np.split(logits,2)
            margins.append(float(np.logaddexp.reduce(second)-np.logaddexp.reduce(first)))
    return np.asarray(margins)


def score_rows(model, tok, rows, device, prompts):
    # Interleave the two views of each review so the batch-of-two path also
    # processes a single incoming review in one encoder call.
    views = [items(tok,rows,False,prompt) for prompt in prompts]
    pairs = [example for group in zip(*views, strict=True) for example in group]
    margins = score(model,tok,pairs,device).reshape(len(rows),len(prompts))
    signs = [-1 if prompt.endswith('_flip') else 1 for prompt in prompts]
    return (margins * signs).mean(axis=1)


def score_reviews(model, tok, rows, device, prompts, excerpt_weight=0., excerpt_kind='verdict'):
    margins = score_rows(model,tok,rows,device,prompts)
    if excerpt_weight:
        positions, excerpts = [], []
        for i,row in enumerate(rows):
            text = guest_review(row['review'])
            excerpt = EXCERPTS[excerpt_kind](text)
            if excerpt != text:
                positions.append(i)
                excerpts.append({'review':excerpt})
        if excerpts:
            local = score_rows(model,tok,excerpts,device,prompts)
            margins[positions] += excerpt_weight*(local-margins[positions])
    return margins


def configure_features(model, name):
    """Select a fixed encoder representation. All weights and the native head stay shared."""
    if name == 'last':
        return
    if name != 'layer_mean':
        raise ValueError(f'Unknown frozen representation: {name}')
    model.encoder.config.output_hidden_states = True

    def mix_layers(encoder, inputs, output):
        # hidden_states[k] is the residual after block k, before final_norm.
        # Use the checkpoint's own frozen normalization for all three depths.
        middle = encoder.final_norm(output.hidden_states[11])
        upper = encoder.final_norm(output.hidden_states[17])
        return type(output)(last_hidden_state=(middle + upper + 2*output.last_hidden_state) * .25)

    model.encoder.register_forward_hook(mix_layers)


def inject_summary(states, mask, markers, summaries):
    """Supply a pooled review vector to the existing two option slots, with opposite signs."""
    scale = ((states.square().mean(2) * mask).sum(1) / mask.sum(1)).sqrt()
    scale = scale / summaries.square().mean(1).clamp_min(1e-8).sqrt()
    delta = summaries * scale[:, None]
    out = states.clone()
    rows = torch.arange(len(states), device=states.device)
    out[rows, markers[:, 0]] -= delta
    out[rows, markers[:, 1]] += delta
    return out


def configure_pool(model, tok):
    def add_review(encoder, inputs, kwargs, output):
        ids, mask = kwargs['input_ids'], kwargs['attention_mask']
        # The question always ends with the second separator. The review follows it.
        review = (ids == tok.sep_token_id).cumsum(1) >= 2
        review &= mask.bool() & (ids != tok.sep_token_id)
        summaries = (output.last_hidden_state * review.unsqueeze(-1)).sum(1) / review.sum(1,keepdim=True).clamp_min(1)
        markers = (ids == tok.mask_token_id).nonzero(as_tuple=False)[:,1].reshape(len(ids),2)
        states = inject_summary(output.last_hidden_state, mask, markers, summaries)
        return type(output)(last_hidden_state=states)

    model.encoder.register_forward_hook(add_review, with_kwargs=True)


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
        run_metrics = json.loads((dest/'metrics.json').read_text(encoding='utf-8'))
        configure_features(model, run_metrics.get('features', 'last'))
        if run_metrics.get('pool_markers'):
            configure_pool(model, tok)
        temp = run_metrics['temperature']
        prompts = run_metrics.get('prompts', [run_metrics.get('prompt', 'original')])
        excerpt_weight = run_metrics.get('excerpt_weight',run_metrics.get('verdict_weight',0.))
        excerpt_kind = run_metrics.get('excerpt_kind','verdict')
        if 'reference_pool' in run_metrics:
            from reference_pool import ReferenceScorer
            predict = ReferenceScorer(model, tok, device, run_metrics, dest).predict
        elif 'depths' in run_metrics:
            from depth_head import DepthScorer
            predict = DepthScorer(model, tok, device, run_metrics, dest).predict
        else:
            def predict(batch):
                return score_reviews(model, tok, batch, device, prompts, excerpt_weight, excerpt_kind)

        rows = read(args.input)
        if args.mode == 'evaluate':
            predict(rows[:1])
            start = time.perf_counter()
            scores = np.array([predict([row])[0] for row in rows])
            elapsed = (time.perf_counter()-start)*1000/len(rows)
            gold = np.array([int(row['label']) for row in rows])
            report(args.output.with_suffix('.metrics.json'), dict(calibrated=metrics(scores,gold,temp),
                   uncalibrated=metrics(scores,gold), single_ms_warm=elapsed))
        else:
            scores = predict(rows)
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
