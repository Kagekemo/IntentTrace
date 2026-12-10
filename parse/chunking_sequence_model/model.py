"""Full Encoder fine-tuning, portable checkpoints, and the standalone Python API."""

import json
import math
from pathlib import Path

import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer

from .boundaries import GAP_FEATURE_NAMES, PREPROCESS_VERSION, lexical_units, split_prompt
from .data import fingerprint, write_json
from .encoding import build_windows
from .progress import progress

BACKBONES = {
    'modernbert-base': 'answerdotai/ModernBERT-base',
    'minilm-l6': 'nreimers/MiniLM-L6-H384-uncased',
    'distilbert-base': 'distilbert/distilbert-base-uncased',
}
FEATURE_VERSIONS = ('adjacent-v1', 'relational-v2')


def device_for(requested='auto'):
    if requested == 'auto':
        requested = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    return torch.device(requested)


def load_encoder(path, *, revision=None, local_files_only=False, cache_dir=None):
    from transformers import AutoConfig

    kwargs = dict(revision=revision, local_files_only=local_files_only, cache_dir=cache_dir)
    config = AutoConfig.from_pretrained(path, **kwargs)
    if config.model_type not in {'bert', 'distilbert', 'modernbert'}:
        raise ValueError(f'Unsupported Encoder architecture: {config.model_type}')
    if config.model_type == 'modernbert':
        config.reference_compile = False
    # Pooler parameters are unnecessary; DistilBERT/ModernBERT have no pooler.
    extra = {'add_pooling_layer': False} if config.model_type == 'bert' else {}
    encoder = AutoModel.from_pretrained(path, config=config, attn_implementation='sdpa',
                                        torch_dtype=torch.float32, **extra, **kwargs)
    tokenizer = AutoTokenizer.from_pretrained(path, use_fast=True, **kwargs)
    tokenizer.padding_side = 'right'
    return encoder, tokenizer


class BoundaryStudent(nn.Module):
    def __init__(self, encoder, width=256, dropout=0.1, feature_version='adjacent-v1'):
        super().__init__()
        self.encoder = encoder
        self.width, self.dropout = width, dropout
        if feature_version not in FEATURE_VERSIONS:
            raise ValueError(f'Unknown boundary feature version: {feature_version}')
        self.feature_version = feature_version
        size = encoder.config.hidden_size
        features = 2*size if feature_version == 'adjacent-v1' else 5*size+len(GAP_FEATURE_NAMES)
        self.head = nn.Sequential(nn.Linear(features, width), nn.GELU(),
                                  nn.Dropout(dropout), nn.Linear(width, 1))

    def forward(self, windows, tokenizer):
        if not windows or any(not w.pairs for w in windows):
            raise ValueError('A training/inference batch requires nonempty boundary windows')
        device = next(self.parameters()).device
        batch = tokenizer.pad([{'input_ids': w.input_ids, 'attention_mask': [1]*len(w.input_ids)}
                               for w in windows], padding=True, return_tensors='pt')
        hidden = self.encoder(input_ids=batch['input_ids'].to(device),
                              attention_mask=batch['attention_mask'].to(device),
                              return_dict=True).last_hidden_state
        # Pooling remains inside autograd, including both neighboring words.
        if self.feature_version == 'relational-v2':
            return self.head(self.relational_features(hidden, windows)).squeeze(-1)
        pairs = []
        for b, window in enumerate(windows):
            pooled = {}
            def mean(indices):
                key = tuple(indices)
                if key not in pooled:
                    pooled[key] = hidden[b, indices].mean(0)
                return pooled[key]
            for left, right in window.pairs:
                pairs.append(torch.cat([mean(left), mean(right)]))
        return self.head(torch.stack(pairs)).squeeze(-1)

    @staticmethod
    def relational_features(hidden, windows):
        """Pool unique words once, then construct all relational features in batch."""
        units, token_batches, token_positions, owners = {}, [], [], []
        pair_indices, neighborhoods, gaps = [], [], []
        for b, window in enumerate(windows):
            if len(window.neighborhoods) != len(window.pairs) or len(window.gap_features) != len(window.pairs):
                raise ValueError('Relational features require aligned neighborhoods and gaps')
            def index(indices):
                key = (b, tuple(indices))
                if key not in units:
                    units[key] = len(units)
                    token_batches.extend([b]*len(indices))
                    token_positions.extend(indices)
                    owners.extend([units[key]]*len(indices))
                return units[key]
            for (left, right), local, gap in zip(window.pairs, window.neighborhoods, window.gap_features):
                if not 2 <= len(local) <= 4 or len(gap) != len(GAP_FEATURE_NAMES):
                    raise ValueError('Invalid relational neighborhood/gap width')
                pair_indices.append([index(left), index(right)])
                neighborhoods.append([index(word) for word in local])
                gaps.append(gap)
        owner = torch.tensor(owners, device=hidden.device)
        pooled = hidden.new_zeros((len(units), hidden.shape[-1])).index_add(
            0, owner, hidden[token_batches, token_positions])
        pooled = pooled/torch.bincount(owner, minlength=len(units)).unsqueeze(1)
        pair = torch.tensor(pair_indices, device=hidden.device)
        left, right = pooled[pair[:, 0]], pooled[pair[:, 1]]
        local_indices = torch.tensor([words+[0]*(4-len(words)) for words in neighborhoods], device=hidden.device)
        mask = hidden.new_tensor([[1.]*len(words)+[0.]*(4-len(words)) for words in neighborhoods])
        local = (pooled[local_indices]*mask.unsqueeze(-1)).sum(1)/mask.sum(1, keepdim=True)
        return torch.cat([left, right, (left-right).abs(), left*right, local, hidden.new_tensor(gaps)], dim=-1)

    def parameter_counts(self):
        return {'encoder': sum(p.numel() for p in self.encoder.parameters()),
                'head': sum(p.numel() for p in self.head.parameters()),
                'total': sum(p.numel() for p in self.parameters()),
                'trainable': sum(p.numel() for p in self.parameters() if p.requires_grad)}


def score_windows(student, tokenizer, records, windows, batch_size=8, *, return_loss=False, pos_weight=1.):
    if batch_size < 1:
        raise ValueError('batch_size must be positive')
    scores = [[None]*max(0, len(lexical_units(r['prompt']))-1) for r in records]
    student.eval()
    loss_total, boundary_count = 0., 0
    with torch.inference_mode():
        for start in progress(range(0, len(windows), batch_size), desc='Score boundaries', unit='batch'):
            batch = windows[start:start+batch_size]
            logits = student(batch, tokenizer)
            if not torch.isfinite(logits).all():
                raise FloatingPointError('Nonfinite validation/inference logits')
            if return_loss:
                labels = [y for w in batch for y in w.labels]
                if len(labels) != logits.numel():
                    raise ValueError('Validation loss requires labels for all boundaries')
                value = torch.nn.functional.binary_cross_entropy_with_logits(
                    logits, logits.new_tensor(labels), pos_weight=logits.new_tensor(pos_weight), reduction='sum')
                if not torch.isfinite(value):
                    raise FloatingPointError('Nonfinite validation loss')
                loss_total += value.item()
                boundary_count += len(labels)
            probabilities = logits.sigmoid().cpu().tolist()
            offset = 0
            for window in batch:
                for gap in window.gaps:
                    if scores[window.record_index][gap] is not None:
                        raise ValueError('Duplicate boundary ownership')
                    scores[window.record_index][gap] = probabilities[offset]
                    offset += 1
    if any(p is None for row in scores for p in row):
        raise ValueError('Missing boundary predictions')
    if return_loss:
        return scores, loss_total/boundary_count if boundary_count else None
    return scores


class SequenceSemanticChunker:
    def __init__(self, student, tokenizer, *, threshold=0.5, max_length=512,
                 overlap=64, device='auto', metadata=None):
        if not math.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError('threshold must be finite and in [0,1]')
        if not tokenizer.is_fast or tokenizer.pad_token_id is None:
            raise ValueError('A fast tokenizer with a padding token is required')
        capacity = student.encoder.config.max_position_embeddings
        if not 4 <= max_length <= capacity:
            raise ValueError(f'max_length must be between 4 and {capacity}')
        if not 0 <= overlap < max_length-tokenizer.num_special_tokens_to_add(pair=False):
            raise ValueError('Invalid overlap')
        self.device = device_for(device)
        self.student = student.to(device=self.device, dtype=torch.float32)
        self.tokenizer = tokenizer
        self.tokenizer.padding_side = 'right'
        self.tokenizer.deprecation_warnings['Asking-to-pad-a-fast-tokenizer'] = True
        self.threshold, self.max_length, self.overlap = threshold, max_length, overlap
        self.metadata = metadata or {}

    @classmethod
    def from_backbone(cls, backbone, *, model_path=None, revision=None, local_files_only=False,
                      cache_dir=None, width=256, dropout=0.1, feature_version='adjacent-v1', **kwargs):
        source = model_path or BACKBONES[backbone]
        encoder, tokenizer = load_encoder(source, revision=revision, local_files_only=local_files_only,
                                           cache_dir=cache_dir)
        expected = {'modernbert-base': 'modernbert', 'minilm-l6': 'bert', 'distilbert-base': 'distilbert'}[backbone]
        if encoder.config.model_type != expected:
            raise ValueError(f'{backbone} requires {expected}, got {encoder.config.model_type}')
        metadata = {'backbone': backbone, 'source': str(source), 'revision': revision,
                    'resolved_revision': getattr(encoder.config, '_commit_hash', None)}
        return cls(BoundaryStudent(encoder, width, dropout, feature_version), tokenizer, metadata=metadata, **kwargs)

    def score(self, prompts, batch_size=8):
        if isinstance(prompts, str):
            raise TypeError('prompts must be a sequence of strings')
        prompts = list(prompts)
        if any(not isinstance(p, str) for p in prompts):
            raise TypeError('prompts must be a sequence of strings')
        records = [{'prompt': p} for p in prompts]
        windows = build_windows(records, self.tokenizer, self.max_length, self.overlap,
                                include_features=self.student.feature_version == 'relational-v2')
        return score_windows(self.student, self.tokenizer, records, windows, batch_size)

    def chunk_batch(self, prompts, batch_size=8):
        if isinstance(prompts, str):
            raise TypeError('prompts must be a sequence of strings')
        prompts = list(prompts)
        scores = self.score(prompts, batch_size)
        return [split_prompt(p, [s >= self.threshold for s in row], index).chunks
                for index, (p, row) in enumerate(zip(prompts, scores))]

    def chunk(self, prompt):
        return self.chunk_batch([prompt])[0]

    def save_pretrained(self, directory):
        from safetensors.torch import save_file

        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.student.encoder.save_pretrained(directory/'encoder', safe_serialization=True)
        self.tokenizer.save_pretrained(directory/'encoder')
        save_file({k: v.detach().cpu().contiguous() for k, v in self.student.head.state_dict().items()},
                  str(directory/'head.safetensors'))
        write_json(directory/'chunker_config.json', {
            'version': 1 if self.student.feature_version == 'adjacent-v1' else 2,
            'feature_version': self.student.feature_version,
            'gap_feature_names': list(GAP_FEATURE_NAMES) if self.student.feature_version == 'relational-v2' else [],
            'preprocess_version': PREPROCESS_VERSION,
            'threshold': self.threshold, 'max_length': self.max_length, 'overlap': self.overlap,
            'width': self.student.width, 'dropout': self.student.dropout,
            'parameter_counts': self.student.parameter_counts(), 'metadata': self.metadata,
            'tokenizer_fingerprint': fingerprint(self.tokenizer.backend_tokenizer.to_str()),
        })

    @classmethod
    def from_pretrained(cls, directory, *, device='auto', threshold=None):
        from safetensors.torch import load_file

        directory = Path(directory)
        config = json.loads((directory/'chunker_config.json').read_text())
        if config.get('version') not in (1, 2) or config.get('preprocess_version') != PREPROCESS_VERSION:
            raise ValueError('Unsupported checkpoint/preprocessing version')
        encoder, tokenizer = load_encoder(directory/'encoder', local_files_only=True)
        if fingerprint(tokenizer.backend_tokenizer.to_str()) != config['tokenizer_fingerprint']:
            raise ValueError('Checkpoint tokenizer fingerprint mismatch')
        feature_version = config.get('feature_version', 'adjacent-v1')
        if config['version'] == 2 and (feature_version != 'relational-v2' or
                                      config.get('gap_feature_names') != list(GAP_FEATURE_NAMES)):
            raise ValueError('Unsupported relational feature schema')
        if config['version'] == 1 and feature_version != 'adjacent-v1':
            raise ValueError('Version 1 checkpoints require adjacent-v1 features')
        student = BoundaryStudent(encoder, config['width'], config['dropout'], feature_version)
        student.head.load_state_dict(load_file(str(directory/'head.safetensors')), strict=True)
        return cls(student, tokenizer, threshold=config['threshold'] if threshold is None else threshold,
                   max_length=config['max_length'], overlap=config['overlap'],
                   device=device, metadata=config['metadata'])
