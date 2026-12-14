"""Train the native Laya scoring MLP on an unsupervised similarity representation."""
import math

import torch
from torch.nn import functional as F

from depth_head import shared_head

# One positive and one negative marker per block, evaluated in a single
# variable-length sequence by both Transformer layers of the same Laya head.
WIDTH = 768


def slots(x):
    groups = math.ceil(x.shape[1] / (WIDTH-16))
    if groups > 15:
        raise ValueError('Too many reference examples for the reserved block indicators')
    content = F.pad(x, (0,groups*(WIDTH-16)-x.shape[1])).reshape(len(x),groups,-1)
    shift = F.pad(content,(16,0)) * 400
    anchors = torch.eye(groups, WIDTH, device=x.device) * 4000
    return torch.stack((anchors-shift,anchors+shift),dim=2).flatten(1,2)


@torch.no_grad()
def forward_slots(model, x, capture=False):
    reader = shared_head(model)
    hidden, outputs = [], []
    if capture:
        hook = reader.scorer[1].register_forward_pre_hook(lambda _,args: hidden.append(args[0]))
    try:
        for batch in x.split(2):
            vectors = slots(batch)
            positions = torch.arange(vectors.size(1),device=x.device).expand(len(batch),-1)
            mask = torch.ones_like(positions,dtype=torch.bool)
            types = torch.zeros(len(batch),device=x.device,dtype=torch.long)
            scores,_ = reader(vectors,mask,positions,mask,types)
            outputs.append(scores[:,1::2].sub(scores[:,::2]).mean(1))
    finally:
        if capture:
            hook.remove()
    return torch.cat(hidden) if capture else torch.cat(outputs)


def solve(design, base, y, penalty, exponent):
    """Newton updates for weighted cross entropy plus an L2 slope penalty."""
    gram = design @ design.T
    count = torch.bincount(y.long(),minlength=2).float()
    weights = (count[1]/count[0]) ** (exponent*(1-y))
    logit = base.clone()
    losses = []
    for _ in range(7):
        p = logit.sigmoid()
        curvature = (p*(1-p)).clamp_min(1e-5)
        target = logit - base + (y-p)/curvature
        normal = gram.clone()
        normal.diagonal().add_(penalty/(weights*curvature))
        rhs = torch.stack((target,torch.ones_like(y)),1)
        z = torch.cholesky_solve(rhs,torch.linalg.cholesky(normal))
        bias = z[:,0].sum()/z[:,1].sum()
        dual = z[:,0]-bias*z[:,1]
        slopes = design.T @ dual
        logit = base + bias + design @ slopes
        loss = F.binary_cross_entropy_with_logits(logit,y,weight=weights,reduction='sum')
        losses.append(float((loss + .5*penalty*slopes.square().sum())/len(y)))
        del normal
    return slopes,bias,logit,losses


@torch.no_grad()
def fit_scorer(model, x, y, penalty=.06, exponent=.5):
    """Use the actual post-attention activations, with two GELU units per block."""
    states = forward_slots(model,x,capture=True)
    n,markers,width = states.shape
    groups = markers//2
    linear,output = model.scorer[1],model.scorer[3]
    selected = output.weight[0].abs().argsort()[:2*groups]
    output.weight[0,selected] = 0

    def native():
        values = model.scorer[1:](states).squeeze(-1)
        return (values[:,1::2]-values[:,::2]).mean(1)

    base = native()
    centers = states.reshape(n,groups,2,width).mean((0,2))
    # Orthogonalize against block identities. This makes the slopes inactive
    # at *every* block center and keeps GELU gates separate from class evidence.
    frame = torch.linalg.qr(centers.T,mode='reduced').Q
    diffs = states[:,1::2]-states[:,::2]
    design = (diffs - (diffs@frame)@frame.T).flatten(1)
    scale = design.norm(dim=1).mean()
    design.div_(scale)
    slopes,bias,ideal,losses = solve(design,base,y,penalty,exponent)
    slopes = slopes.reshape(groups,width) * (groups/(2*scale))
    slopes -= (slopes@frame)@frame.T
    # A shared positive offset for the matching pair cancels on subtraction.
    margin = 40.
    gates = (2*margin*torch.linalg.pinv(centers)).T
    signs = x.new_tensor([-1.,1.])
    linear.weight[selected] = (gates[:,None]+signs[None,:,None]*slopes[:,None]).flatten(0,1)
    linear.bias[selected] = -margin
    output.weight[0,selected] = signs.repeat(groups)
    actual = native()+bias
    error = float((actual-ideal).abs().max())
    if not math.isfinite(error) or error > .005:
        raise RuntimeError(f'Native MLP failed to reproduce its fit, max error {error}')
    return dict(intercept=float(bias),loss=losses,penalty=penalty,class_exponent=exponent,
                max_training_logit_error=error,channels=selected.tolist())
