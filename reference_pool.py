"""Label-free pooling against training references for the Laya decision head."""
import hashlib
import json

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from torch.nn import functional as F

from cv_features import DEPTHS, POOL, prepare_inputs, summarize_layers
from cv_hotel import CACHE, CV_ROOT
from decision import checksum, guest_review
from hotel import report
from laya.train import collate_items
from reference_head import forward_slots


def digest(path):
    # The bank can exceed 700 MiB. Avoid an additional full copy in RAM.
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def prompts(config):
    return sorted({p for group in config['views'] for p in group['prompts']})


def assemble(config, source):
    groups = []
    for view in config['views']:
        layers = [DEPTHS.index(d) for d in view['depths']]
        pool = POOL.index(view['pool'])
        pieces = [torch.from_numpy(np.stack([source[p][:,d,pool] for d in layers],axis=1))
                  for p in view['prompts']]
        groups.append(torch.stack(pieces).float().mean(0).flatten(1))
    return groups


def cached_features(config, rows, tokenizer, encoder):
    source = {}
    for p in prompts(config):
        folder = CACHE/p
        meta = json.loads((folder/'config.json').read_text(encoding='utf-8'))
        encoded,prefix = prepare_inputs(tokenizer,rows,p)
        token_hash = hashlib.sha256(json.dumps([e['ids'] for e in encoded]).encode()).hexdigest()
        if (meta['encoder']!=encoder or meta['ids_sha256']!=token_hash or meta['prompt']!=p
                or meta['depths']!=list(DEPTHS) or meta['pools']!=list(POOL) or meta['opening']
                or meta['prefix']!=prefix or meta['data']!=json.loads((CV_ROOT/'protocol.json').read_text())):
            raise ValueError(f'Incompatible frozen state cache for {p}')
        source[p] = np.load(folder/'features.npy', mmap_mode='r')
    return assemble(config,source)


@torch.no_grad()
def live_features(config, rows, model, tokenizer, device):
    source = {}
    for p in prompts(config):
        encoded,prefix = prepare_inputs(tokenizer,rows,p)
        pieces = []
        for i in range(0,len(rows),2):
            batch = collate_items([encoded[i:i+2]],tokenizer.pad_token_id)
            mask = batch['attention_mask'].to(device)
            output = model.encoder(input_ids=batch['input_ids'].to(device),attention_mask=mask,
                                   output_hidden_states=True)
            pooled = summarize_layers(output,batch,mask,prefix,p.endswith('_flip'))
            pieces.append(pooled.half().cpu().numpy())
        source[p] = np.concatenate(pieces)
    return assemble(config,source)


def vectorizer(spec, vocab=None):
    return TfidfVectorizer(analyzer='char',ngram_range=tuple(spec['ngram']),min_df=spec['min_df'],
                           sublinear_tf=True,binary=spec.get('binary',False),
                           vocabulary=vocab,dtype=np.float32)


def texts(rows):
    return [guest_review(r['review']) for r in rows]


class ReferencePool:
    """Whiten similarities to the training rows. No labels enter this transform."""
    def __init__(self,config,device):
        self.config = config
        self.device = device
        self.bank = {}

    def similarity(self,features,rows,fit=False):
        cov = 0.
        for j,view in enumerate(self.config['views']):
            x = features[j].to(self.device)
            center,ref = f'mean{j}',f'states{j}'
            if fit:
                self.bank[center] = x.mean(0)
            x = F.normalize(x-self.bank[center])
            if fit:
                self.bank[ref] = x
            cov = cov + view['weight'] * (x@self.bank[ref].T)
        kernel = (self.config['gamma']*(cov-1)).exp()
        fraction = self.config.get('lex_weight',0.)
        if fraction:
            if fit:
                self.vec = vectorizer(self.config['lex'])
                self.lex = self.vec.fit_transform(texts(rows)).tocsr()
                x = self.lex
            else:
                x = self.vec.transform(texts(rows))
            local = torch.from_numpy((x@self.lex.T).toarray()).to(self.device)
            kernel = (1-fraction)*kernel + fraction*local
        return kernel

    def fit(self,features,rows):
        k = self.similarity(features,rows,True)
        k.diagonal().add_(1e-5)
        self.bank['factor'] = torch.linalg.cholesky(k)
        return self.bank['factor']

    def transform(self,features,rows):
        k = self.similarity(features,rows)
        return torch.linalg.solve_triangular(self.bank['factor'],k.T,upper=False).T.contiguous()

    def save(self,folder):
        tensors = dict(self.bank)
        if self.config.get('lex_weight'):
            report(folder/'vocab.json',self.vec.get_feature_names_out().tolist())
            tensors.update(idf=torch.from_numpy(self.vec.idf_), data=torch.from_numpy(self.lex.data),
                           indices=torch.from_numpy(self.lex.indices), indptr=torch.from_numpy(self.lex.indptr))
        save_file({k:v.contiguous().cpu() for k,v in tensors.items()},str(folder/'references.safetensors'))

    def load(self,folder):
        tensors = load_file(str(folder/'references.safetensors'))
        if self.config.get('lex_weight'):
            vocab = json.loads((folder/'vocab.json').read_text(encoding='utf-8'))
            self.vec = vectorizer(self.config['lex'],vocab)
            self.vec.idf_ = tensors.pop('idf').numpy()
            arrays = tuple(tensors.pop(k).numpy() for k in ['data','indices','indptr'])
            self.lex = csr_matrix(arrays,shape=(len(arrays[2])-1,len(vocab)))
        self.bank = {k:v.to(self.device) for k,v in tensors.items()}
        return self


class ReferenceScorer:
    def __init__(self,model,tok,device,metadata,folder):
        if checksum(model.encoder.state_dict().items()) != metadata['encoder_sha256']:
            raise ValueError('Frozen encoder mismatch')
        for name,value in metadata['sha256'].items():
            if digest(folder/name) != value:
                raise ValueError(f'Changed reference model artifact {name}')
        self.model,self.tok,self.device = model.eval(),tok,device
        self.config = metadata['reference_pool']
        self.pool = ReferencePool(self.config,device).load(folder)
        self.bias = metadata['fit']['intercept']

    def predict(self,rows):
        results = []
        for i in range(0,len(rows),32):
            batch = rows[i:i+32]
            features = live_features(self.config,batch,self.model,self.tok,self.device)
            x = self.pool.transform(features,batch)
            results.append(forward_slots(self.model,x)+self.bias)
        return torch.cat(results).cpu().numpy().astype(np.float64)
