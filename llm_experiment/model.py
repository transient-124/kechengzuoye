"""GPT-2 style decoder-only language model (small tier, 10-30M parameters)."""

import math
from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    vocab_size: int = 16384
    n_positions: int = 256
    n_embd: int = 288
    n_layer: int = 6
    n_head: int = 6
    mlp_ratio: int = 4
    dropout: float = 0.0
    bias: bool = True
    tied: bool = True

    @classmethod
    def from_dict(cls, d):
        return cls(**{k: d[k] for k in d if k in cls.__dataclass_fields__})

    def to_dict(self):
        return asdict(self)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        self.n_head = cfg.n_head
        self.n_embd = cfg.n_embd
        self.head_dim = cfg.n_embd // cfg.n_head
        self.c_attn = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=cfg.bias)
        self.c_proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=cfg.bias)
        self.dropout = cfg.dropout
        self.last_max_logit = None

    def forward(self, x, record_attn=False):
        B, T, C = x.shape
        qkv = self.c_attn(x)
        q, k, v = qkv.split(self.n_embd, dim=2)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        if record_attn:
            # Diagnostic path: materialize attention logits to record the maximum.
            scale = 1.0 / math.sqrt(self.head_dim)
            scores = (q @ k.transpose(-2, -1)) * scale
            mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=1)
            scores = scores.masked_fill(mask, float("-inf"))
            with torch.no_grad():
                self.last_max_logit = scores.detach().float().max().item()
            attn = torch.softmax(scores.float(), dim=-1).to(q.dtype)
            y = attn @ v
        else:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                                               dropout_p=self.dropout if self.training else 0.0)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.c_proj(y)


class MLP(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        hidden = cfg.mlp_ratio * cfg.n_embd
        self.c_fc = nn.Linear(cfg.n_embd, hidden, bias=cfg.bias)
        self.gelu = nn.GELU(approximate="tanh")
        self.c_proj = nn.Linear(hidden, cfg.n_embd, bias=cfg.bias)
        self.dropout = cfg.dropout

    def forward(self, x):
        x = self.gelu(self.c_fc(x))
        x = self.c_proj(x)
        if self.dropout > 0:
            x = F.dropout(x, p=self.dropout, training=self.training)
        return x


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.ln_1 = nn.LayerNorm(cfg.n_embd, eps=1e-5, elementwise_affine=True)
        self.attn = CausalSelfAttention(cfg)
        self.ln_2 = nn.LayerNorm(cfg.n_embd, eps=1e-5, elementwise_affine=True)
        self.mlp = MLP(cfg)

    def forward(self, x, record_attn=False):
        x = x + self.attn(self.ln_1(x), record_attn=record_attn)
        x = x + self.mlp(self.ln_2(x))
        return x


class GPT(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.wpe = nn.Embedding(cfg.n_positions, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.n_embd, eps=1e-5, elementwise_affine=True)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        if cfg.tied:
            self.lm_head.weight = self.wte.weight

        self.apply(self._init_weights)
        for name, p in self.named_parameters():
            if name.endswith("c_proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2.0 * cfg.n_layer))

        self.last_max_attn_logit = None
        self.last_layer_max_logits = None

    @staticmethod
    def _init_weights(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)
        if isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(self, idx, targets=None, record_attn=False):
        B, T = idx.shape
        if T > self.cfg.n_positions:
            raise ValueError(f"sequence length {T} > n_positions {self.cfg.n_positions}")
        pos = torch.arange(T, device=idx.device)
        x = self.drop(self.wte(idx) + self.wpe(pos))
        for blk in self.blocks:
            x = blk(x, record_attn=record_attn)
        x = self.ln_f(x)
        logits = self.lm_head(x)

        if record_attn:
            vals = [b.attn.last_max_logit for b in self.blocks]
            self.last_layer_max_logits = vals
            self.last_max_attn_logit = max(vals) if vals else 0.0

        if targets is not None:
            loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)),
                                   targets.reshape(-1))
            return logits, loss
        return logits


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def param_groups(model, mode="hidden"):
    """Split parameters into (muon_params, sgd_params).

    mode == "hidden": Muon gets 2D hidden weight matrices inside transformer blocks
        (attention qkv/proj and MLP fc1/fc2); embeddings (wte, wpe), output head
        (tied with wte here), LayerNorm weights/biases and all biases go to momentum SGD.
    mode == "all2d": Muon gets every 2D parameter (including embeddings / output head
        and positional embedding); 1D parameters (LayerNorm, biases) go to momentum SGD.
    """
    muon, sgd = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_embedding = name in ("wte.weight", "wpe.weight", "lm_head.weight")
        if mode == "all2d":
            (muon if p.ndim == 2 else sgd).append(p)
        else:
            if p.ndim == 2 and not is_embedding:
                muon.append(p)
            else:
                sgd.append(p)
    return muon, sgd
