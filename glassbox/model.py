"""A small GPT with the seams left visible.

Everything the analysis code needs to poke at is an explicit argument to
forward(): which heads and neurons to knock out, how to knock them out, and
whether to keep the intermediate activations. No forward hooks, no magic.

The browser engine (web/src/engine/model.ts) mirrors this file line by line.
Keep them in step: scripts/make_fixtures.py exports fixtures the web tests check.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Config:
    vocab_size: int = 1024
    n_ctx: int = 256
    d_model: int = 192
    n_layers: int = 4
    n_heads: int = 6
    d_mlp: int = 768
    dropout: float = 0.1

    @property
    def d_head(self) -> int:
        return self.d_model // self.n_heads

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Ablation:
    """What to switch off for one forward pass.

    heads:   set of (layer, head)
    neurons: set of (layer, neuron) in the MLP hidden layer
    mode:    "zero" replaces the output with 0, "mean" with its average over
             the training data (stored on the model as head_mean / neuron_mean).
             Mean ablation is the gentler, more honest default: zeroing a
             component also removes whatever constant bias it contributes.
    """

    heads: set[tuple[int, int]] = field(default_factory=set)
    neurons: set[tuple[int, int]] = field(default_factory=set)
    mode: str = "mean"

    def empty(self) -> bool:
        return not self.heads and not self.neurons


class Attention(nn.Module):
    def __init__(self, cfg: Config, layer: int):
        super().__init__()
        self.cfg, self.layer = cfg, layer
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model)
        self.out = nn.Linear(cfg.d_model, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)
        self.register_buffer("mask", torch.tril(torch.ones(cfg.n_ctx, cfg.n_ctx, dtype=torch.bool)), persistent=False)
        # mean of each head's output (z, before the output projection)
        self.register_buffer("head_mean", torch.zeros(cfg.n_heads, cfg.d_head))
        # Use the fused kernel (flash attention on CUDA) when no pattern is
        # needed. Off by default so analysis runs the plain, readable path.
        self.fused = False

    def forward(self, x, ablation: Ablation | None, cache: dict | None):
        B, T, _ = x.shape
        H, Dh = self.cfg.n_heads, self.cfg.d_head
        q, k, v = self.qkv(x).split(self.cfg.d_model, dim=-1)
        q, k, v = (t.view(B, T, H, Dh).transpose(1, 2) for t in (q, k, v))
        if self.fused and cache is None:
            p = self.drop.p if self.training else 0.0
            z = F.scaled_dot_product_attention(q, k, v, dropout_p=p, is_causal=True)
        else:
            scores = (q @ k.transpose(-1, -2)) / math.sqrt(Dh)
            scores = scores.masked_fill(~self.mask[:T, :T], float("-inf"))
            pattern = scores.softmax(-1)
            z = self.drop(pattern) @ v  # B H T Dh
        if cache is not None:
            cache[f"attn.{self.layer}.pattern"] = pattern
            cache[f"attn.{self.layer}.z"] = z
        if ablation is not None:
            heads = [h for (l, h) in ablation.heads if l == self.layer]
            if heads:
                z = z.clone()
                z[:, heads] = self.head_mean[heads][:, None] if ablation.mode == "mean" else 0.0
        return self.out(z.transpose(1, 2).reshape(B, T, -1))


class MLP(nn.Module):
    def __init__(self, cfg: Config, layer: int):
        super().__init__()
        self.layer = layer
        self.up = nn.Linear(cfg.d_model, cfg.d_mlp)
        self.down = nn.Linear(cfg.d_mlp, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)
        self.register_buffer("neuron_mean", torch.zeros(cfg.d_mlp))

    def forward(self, x, ablation: Ablation | None, cache: dict | None):
        a = F.gelu(self.up(x), approximate="tanh")
        if cache is not None:
            cache[f"mlp.{self.layer}.post"] = a
        if ablation is not None:
            idx = [n for (l, n) in ablation.neurons if l == self.layer]
            if idx:
                a = a.clone()
                a[..., idx] = self.neuron_mean[idx] if ablation.mode == "mean" else 0.0
        return self.drop(self.down(a))


class Block(nn.Module):
    def __init__(self, cfg: Config, layer: int):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.attn = Attention(cfg, layer)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.mlp = MLP(cfg, layer)
        self.drop = nn.Dropout(cfg.dropout)
        self.layer = layer

    def forward(self, x, ablation, cache):
        x = x + self.drop(self.attn(self.ln1(x), ablation, cache))
        x = x + self.mlp(self.ln2(x), ablation, cache)
        if cache is not None:
            cache[f"resid.{self.layer}"] = x
        return x


class GPT(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.tok = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos = nn.Embedding(cfg.n_ctx, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(Block(cfg, i) for i in range(cfg.n_layers))
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.apply(self._init)
        for name, p in self.named_parameters():
            if name.endswith("out.weight") or name.endswith("down.weight"):
                nn.init.normal_(p, std=0.02 / math.sqrt(2 * cfg.n_layers))

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, idx, ablation: Ablation | None = None, cache: dict | None = None):
        """idx: B x T token ids. Returns B x T x vocab logits.

        Pass a dict as `cache` to collect patterns, head outputs, MLP
        activations and the residual stream after every block.
        """
        B, T = idx.shape
        if ablation is not None and ablation.empty():
            ablation = None
        x = self.tok(idx) + self.pos(torch.arange(T, device=idx.device))
        x = self.drop(x)
        if cache is not None:
            cache["embed"] = x
        for block in self.blocks:
            x = block(x, ablation, cache)
        # weight tying: the unembedding is the token embedding
        return self.ln_f(x) @ self.tok.weight.T

    def loss(self, idx, targets, ablation: Ablation | None = None):
        logits = self(idx, ablation)
        return F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))

    @torch.no_grad()
    def generate(self, idx, n: int, temperature: float = 0.8, top_k: int | None = 40, ablation=None):
        for _ in range(n):
            logits = self(idx[:, -self.cfg.n_ctx :], ablation)[:, -1] / max(temperature, 1e-6)
            if top_k:
                v, _ = logits.topk(top_k)
                logits[logits < v[:, [-1]]] = float("-inf")
            idx = torch.cat([idx, torch.multinomial(logits.softmax(-1), 1)], dim=1)
        return idx


def load_checkpoint(path, map_location="cpu") -> GPT:
    ck = torch.load(path, map_location=map_location, weights_only=False)
    model = GPT(Config(**ck["config"]))
    model.load_state_dict(ck["model"])
    model.eval()
    return model
