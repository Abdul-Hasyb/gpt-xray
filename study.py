"""Two questions about the trained model: how good is it next to simple counting, and what does each head do?"""
import json
import math

import numpy as np
import torch
from torch.nn import functional as F

from gpt_xray.tokenizer import Tokenizer
from export_web import load

CTX = 128


def loss_of(model, x):
    """Average surprise (in nats) on every held-out token, read in blocks of 128."""
    with torch.no_grad():
        parts = [F.cross_entropy(model(a).flatten(0, 1), b.flatten(), reduction="sum").item()
                 for a, b in zip(x[:-1].view(-1, CTX).split(32), x[1:].view(-1, CTX).split(32))]
    return sum(parts) / (len(x) - 1)


def counting(train, test, size, order, d=0.75):
    """Guess the next token from how often it followed the same order-1 tokens in training (absolute discounting).
    Every run of up to four tokens fits in one 64-bit number, so numpy can count them all at once."""
    train, test = np.asarray(train, np.int64), np.asarray(test, np.int64)
    j = np.arange(1, len(test))
    p = np.full(len(j), 1.0 / size)
    for n in range(order):
        ctx = lambda seq, at: sum((seq[at - k] << (10 * (k - 1)) for k in range(1, n + 1)), np.zeros(len(at), np.int64))
        at = np.arange(n, len(train))
        c_tr = ctx(train, at)
        runs, run_n = np.unique((c_tr << 10) | train[at], return_counts=True)
        ctxs, totals = np.unique(c_tr, return_counts=True)
        same, kinds = np.unique(runs >> 10, return_counts=True)
        assert (same == ctxs).all()
        q = j[j >= n]
        c_te = ctx(test, q)
        i = np.minimum(np.searchsorted(ctxs, c_te), len(ctxs) - 1)
        k = np.minimum(np.searchsorted(runs, (c_te << 10) | test[q]), len(runs) - 1)
        hits = np.where(runs[k] == ((c_te << 10) | test[q]), run_n[k], 0)
        lower = p[j >= n]
        p[j >= n] = np.where(ctxs[i] == c_te, np.maximum(hits - d, 0) / totals[i] + d * kinds[i] / totals[i] * lower, lower)
    return float(-np.log(p).mean())


if __name__ == "__main__":
    tok = Tokenizer.load("tokens.json")
    train, test = (tok.encode(open(f"data/{s}.txt").read()) for s in ("train", "val"))
    x = torch.tensor(test[: (len(test) - 1) // CTX * CTX + 1])
    exact, model = loss_of(load(rounded=False), x), load()
    base = loss_of(model, x)
    out = dict(tokens=len(x) - 1, exact_weights=round(math.exp(exact), 2), web_weights=round(math.exp(base), 2), counting={}, heads=[])
    for name, order in (("single", 1), ("pairs", 2), ("triples", 3), ("fours", 4)):
        out["counting"][name] = round(math.exp(counting(train, test[: len(x)], len(tok.pieces), order)), 2)
    # where every head looks, on average, over 80 blocks of held-out text
    blocks, sums, seen = x[:-1].view(-1, CTX)[::9][:80], torch.zeros(4, 4, 5), 0
    for b in blocks:
        keep = []
        with torch.no_grad():
            model(b[None], keep)
        look = torch.stack([k[0] for k in keep])  # layer, head, from, to
        t = torch.arange(CTX)
        gap = t[:, None] - t[None]
        same = (b[:, None] == b[None]) & (gap > 0)
        after = torch.zeros_like(same)
        after[:, 1:] = same[:, :-1]  # the token that came right after an earlier copy of this one
        after &= gap > 0
        late = t >= 16
        for i, mask in enumerate((gap == 0, gap == 1, (gap >= 2) & (gap <= 5), same, after)):
            sums[:, :, i] += (look * mask)[:, :, late].sum(-1).mean(-1)
        seen += 1
    shares = sums / seen
    for l in range(4):
        for h in range(4):
            model.blocks[l].attn.off = (h,)
            out["heads"].append(dict(layer=l + 1, head=h + 1, **{k: round(v, 3) for k, v in zip(("itself", "one_back", "two_to_five_back", "earlier_copies", "after_earlier_copies"), shares[l, h].tolist())},
                                     without=round(math.exp(loss_of(model, x)), 2)))
            model.blocks[l].attn.off = ()
    json.dump(out, open("results/study.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "heads"}))
    for h in out["heads"]:
        print(h)
