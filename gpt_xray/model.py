"""The model, with nothing hidden: attention, a feed-forward layer, and a shortcut around both, four times."""
import math

import torch
from torch import nn
from torch.nn import functional as F


class Norm(nn.Module):
    """Scale each vector to unit size, then let the model choose how loud each part is."""

    def __init__(self, d):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(d))

    def forward(self, x):
        return self.scale * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5)


def turn(x, cos, sin):
    """Rotary positions: turn pairs of numbers by an angle that depends on where the token stands."""
    a, b = x.chunk(2, -1)
    return torch.cat([a * cos - b * sin, a * sin + b * cos], -1)


class Attention(nn.Module):
    def __init__(self, d, heads, drop):
        super().__init__()
        self.h, self.drop, self.off = heads, drop, ()
        self.qkv, self.out = nn.Linear(d, 3 * d, bias=False), nn.Linear(d, d, bias=False)

    def forward(self, x, cos, sin, keep=None):
        b, t, d = x.shape
        q, k, v = self.qkv(x).view(b, t, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        q, k = turn(q, cos, sin), turn(k, cos, sin)
        if self.off:  # switched-off heads pass nothing on
            v = v.clone()
            v[:, list(self.off)] = 0
        if keep is None:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=self.drop if self.training else 0)
        else:  # the same sum, written out, so the pattern can be shown
            score = q @ k.transpose(-1, -2) / math.sqrt(d // self.h)
            look = score.masked_fill(torch.ones(t, t).triu(1).bool(), -torch.inf).softmax(-1)
            keep.append(look)
            y = look @ v
        return self.out(y.transpose(1, 2).reshape(b, t, d))


class Block(nn.Module):
    def __init__(self, d, heads, hidden, drop):
        super().__init__()
        self.n1, self.attn, self.n2 = Norm(d), Attention(d, heads, drop), Norm(d)
        self.gate, self.up, self.down = (nn.Linear(d, hidden, bias=False), nn.Linear(d, hidden, bias=False), nn.Linear(hidden, d, bias=False))
        self.drop = nn.Dropout(drop)

    def forward(self, x, cos, sin, keep=None):
        x = x + self.drop(self.attn(self.n1(x), cos, sin, keep))
        y = self.n2(x)
        return x + self.drop(self.down(F.silu(self.gate(y)) * self.up(y)))


class TinyGPT(nn.Module):
    def __init__(self, vocab=1024, d=160, layers=4, heads=4, hidden=416, context=128, drop=0.1):
        super().__init__()
        self.config = dict(vocab=vocab, d=d, layers=layers, heads=heads, hidden=hidden, context=context, drop=drop)
        self.emb = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList(Block(d, heads, hidden, drop) for _ in range(layers))
        self.norm = Norm(d)
        half = d // heads // 2
        angle = torch.arange(context)[:, None] / 10000 ** (torch.arange(half) / half)
        self.register_buffer("cos", angle.cos(), persistent=False)
        self.register_buffer("sin", angle.sin(), persistent=False)
        for name, p in self.named_parameters():
            if p.dim() == 2:
                nn.init.normal_(p, std=0.02 / math.sqrt(2 * layers) if name.endswith(("out.weight", "down.weight")) else 0.02)

    def forward(self, ids, keep=None, lens=None):
        """Scores for the next token at every position. `keep` collects attention, `lens` the guess after each layer."""
        t = ids.size(1)
        x = self.emb(ids)
        for block in self.blocks:
            x = block(x, self.cos[:t], self.sin[:t], keep)
            if lens is not None:
                lens.append(self.norm(x) @ self.emb.weight.T)
        return self.norm(x) @ self.emb.weight.T

    @torch.no_grad()
    def write(self, ids, n, temperature=0.8, top=40, seed=0):
        self.eval()
        dice = torch.Generator().manual_seed(seed)
        for _ in range(n):
            y = self(torch.tensor([ids[-self.config["context"]:]]))[0, -1] / temperature
            best, where = y.topk(top)
            ids = ids + [where[torch.multinomial(best.softmax(-1), 1, generator=dice)].item()]
        return ids
