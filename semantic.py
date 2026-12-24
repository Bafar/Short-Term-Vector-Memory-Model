"""Frozen local Qwen3-Embedding-0.6B for memory management only."""
from functools import lru_cache
import hashlib
import os
from pathlib import Path

import torch
from torch.nn.functional import normalize
from transformers import AutoModel, AutoTokenizer


DEFAULT = Path(__file__).resolve().parents[2] / '实习资料综合文件' / 'Qwen3-Embedding-0.6B'


def resolve(path):
    root = Path(path).expanduser().resolve()
    for folder in (root, root / 'snapshots' / 'master'):
        if all((folder / name).is_file() for name in ('model.safetensors', 'config.json', 'tokenizer.json')):
            return folder
    raise FileNotFoundError(f'请设置 EMBEDDING_DIR 为 Qwen3-Embedding-0.6B 本地目录：{root}')


class SemanticEncoder:
    def __init__(self, path, device):
        folder = resolve(path)
        digest = hashlib.sha256(b'qwen3-last-fact-v1')
        for name in ('config.json', 'tokenizer_config.json', 'tokenizer.json', 'model.safetensors'):
            with (folder / name).open('rb') as handle:
                digest.update(hashlib.file_digest(handle, 'sha256').digest())
        self.identity = digest.hexdigest()
        self.device = torch.device(device)
        dtype = torch.bfloat16 if self.device.type == 'cuda' else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True, padding_side='left')
        self.model = AutoModel.from_pretrained(folder, local_files_only=True, dtype=dtype).to(self.device)
        if self.model.config.model_type != 'qwen3' or self.model.config.hidden_size != 1024:
            raise ValueError('不是 1024 维 Qwen3-Embedding 模型')
        self.model.requires_grad_(False).eval()

    @torch.inference_mode()
    def encode(self, texts):
        tokens = self.tokenizer(texts, padding=True, return_tensors='pt', truncation=False)
        if tokens.input_ids.shape[1] > 2048:
            raise ValueError('语义编码输入超过 2048 token')
        hidden = self.model(**tokens.to(self.device), use_cache=False).last_hidden_state[:, -1].float()
        vectors = normalize(hidden, dim=-1).cpu()
        if not torch.isfinite(vectors).all() or (vectors.norm(dim=-1) < .99).any():
            raise ValueError('语义向量异常')
        return vectors


@lru_cache(maxsize=1)
def shared_encoder(path=None, device=None):
    return SemanticEncoder(path or os.environ.get('EMBEDDING_DIR') or DEFAULT,
                           device or os.environ.get('EMBEDDING_DEVICE') or
                           ('cuda' if torch.cuda.is_available() else 'cpu'))


def fact_text(address, value):
    subject, attribute, scope = address
    return f'{subject}的{attribute}（{scope}）：{value}'


def similarities(query, entries):
    if not entries:
        return {}
    bank = normalize(torch.stack([entry.semantic for entry in entries.values()]).float(), dim=-1)
    scores = (bank @ query.float()).clamp(0, 1)
    return dict(zip(entries, scores.tolist(), strict=True))
