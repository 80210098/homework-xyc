"""Reuse the Laya decision head for the full review, its opening and frozen layer means."""
import copy
from types import SimpleNamespace

import numpy as np
import torch
from laya.common import build_head
from laya.train import collate_items, encode_item
from safetensors.torch import load_file
from torch.nn import functional as F


class EncodedStates(torch.nn.Module):
    def forward(self, input_ids, attention_mask):
        return SimpleNamespace(last_hidden_state=input_ids)


def shared_head(model):
    # A shallow copy shares the actual modules/weights with the deployed model.
    # Feeding precomputed states avoids encoding already contextualized vectors again.
    reader = copy.copy(model)
    reader._modules = dict(model._modules, encoder=EncodedStates())
    return reader.eval()


def depth_pairs(features, center, anchors, amplitude):
    centered = features - center
    normalized = F.normalize(centered.flatten(1), dim=1).reshape_as(centered)
    shift = amplitude * normalized
    return torch.stack((anchors - shift, anchors + shift), dim=2)


def pair_logits(reader, pairs):
    count = pairs.size(0)
    slots = torch.arange(2, device=pairs.device).expand(count, 2)
    mask = torch.ones_like(slots, dtype=torch.bool)
    types = torch.zeros(count, dtype=torch.long, device=pairs.device)
    logits, _ = reader(pairs, mask, slots, mask, types)
    return logits[:, 1] - logits[:, 0]


class DepthScorer:
    """Run both choice orders with one encoder and one shared decision head."""
    def __init__(self, model, tok, device, metadata, directory=None):
        from decision import LIMIT, PREFIX, items
        self.model = model.eval()
        self.reader = shared_head(model)
        self.tok = tok
        self.device = device
        self.metadata = metadata
        self.depths = metadata['depths']
        self.prompts = metadata['prompts']
        if self.prompts != ['guest', 'guest_flip']:
            raise ValueError('Layer pooling expects the guest question in both option orders')
        self.limit, self.prefix = LIMIT, PREFIX
        self.make_items = items
        template = items(tok, [{'review':'x'}], False, self.prompts[0])[0]
        self.header_size = len(build_head(tok, template['q'], PREFIX)[0])
        if directory is not None:
            params = load_file(str(directory/'pooling.safetensors'))
            self.center = params['center'].to(device)
            self.anchors = params['anchors'].to(device)

    def encode(self, row, with_layers):
        records = [self.make_items(self.tok, [row], False, p)[0] for p in self.prompts]
        examples = [encode_item(self.tok, r, self.limit, self.prefix) for r in records]
        batch = collate_items([examples], self.tok.pad_token_id)
        mask = batch['attention_mask'].to(self.device)
        output = self.model.encoder(input_ids=batch['input_ids'].to(self.device), attention_mask=mask,
                                    output_hidden_states=with_layers)
        return output, mask, batch

    def pool(self, output, mask):
        hidden = torch.stack([output.hidden_states[d] for d in self.depths])
        hidden = F.layer_norm(hidden, (hidden.shape[-1],))
        pos = torch.arange(mask.shape[1], device=self.device)
        review = (pos >= self.header_size) & (pos < mask.sum(1, keepdim=True)-1)
        means = (hidden*review[None,:,:,None]).sum(2) / review.sum(1).clamp_min(1)[None,:,None]
        return means.mean(1)

    def main_margin(self, output, mask, batch):
        logits, _ = self.reader(output.last_hidden_state, mask, batch['marker_pos'].to(self.device),
                                batch['marker_mask'].to(self.device), batch['qtype'].to(self.device))
        margins = logits[:, 1] - logits[:, 0]
        return (margins[0] - margins[1]) * .5

    @torch.no_grad()
    def training_features(self, rows):
        features = []
        for i, row in enumerate(rows):
            output, mask, _ = self.encode(row, True)
            features.append(self.pool(output, mask))
            if (i+1)%500 == 0:
                print('Encoded', i+1, '/', len(rows), flush=True)
        return torch.stack(features)

    @torch.no_grad()
    def components(self, row):
        from decision import guest_review, opening_excerpt
        output, mask, batch = self.encode(row, True)
        features = self.pool(output, mask)
        main = self.main_margin(output, mask, batch)
        text = guest_review(row['review'])
        excerpt = opening_excerpt(text)
        if excerpt != text:
            local = self.main_margin(*self.encode({'review': excerpt}, False))
            main = main + self.metadata['excerpt_weight'] * (local-main)
        pairs = depth_pairs(features[None], self.center, self.anchors, self.metadata['amplitude'])[0]
        depth = torch.cat([pair_logits(self.reader, chunk) for chunk in pairs.split(2)]).mean()
        return torch.stack((main, depth))

    def predict(self, rows):
        components = torch.stack([self.components(row) for row in rows]).cpu().numpy().astype(np.float64)
        return combine(components, self.metadata)


def combine(components, metadata):
    full = components[:, 0] / metadata['main_temperature']
    pooled = (components[:, 1] + metadata['target_center']) / metadata['depth_temperature']
    weight = metadata['depth_weight']
    return (1-weight)*full + weight*pooled - metadata['threshold']
