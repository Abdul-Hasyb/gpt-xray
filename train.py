"""Train the small GPT behind GPT X-Ray. About 45 minutes on one laptop processor core, a few minutes on a small graphics card."""
import argparse
import json
import math
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from gpt_xray.model import TinyGPT
from gpt_xray.tokenizer import Tokenizer

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--lr", type=float, default=1.5e-3, help="AdamW learning rate")
    ap.add_argument("--muon", type=float, default=0, help="Muon learning rate for the weight matrices; 0 means AdamW for everything")
    ap.add_argument("--every", type=int, default=500)
    ap.add_argument("--test-tokens", type=int, default=0, help="score on only this many held-out tokens (quick runs)")
    ap.add_argument("--out", default="model.pt")
    ap.add_argument("--log", default="results/training.json")
    a = ap.parse_args()
    torch.manual_seed(1)
    where = "cuda" if torch.cuda.is_available() else "cpu"
    text = {s: Path(f"data/{s}.txt").read_text() for s in ("train", "val")}
    if not Path("tokens.json").exists():
        Tokenizer.train(text["train"], 1024).save("tokens.json")
    tok = Tokenizer.load("tokens.json")
    ids = {s: torch.tensor(tok.encode(t)) for s, t in text.items()}
    model = TinyGPT(vocab=len(tok.pieces)).to(where)
    ctx = model.config["context"]
    print({s: len(x) for s, x in ids.items()}, f"tokens, {sum(p.numel() for p in model.parameters()):,} weights", flush=True)
    matrices = [p for n, p in model.named_parameters() if p.dim() == 2 and n != "emb.weight"]
    scales = [p for p in model.parameters() if p.dim() != 2]
    if a.muon:  # Muon for the matrices inside the blocks, AdamW for the word table and the norms
        opts = [torch.optim.Muon(matrices, lr=a.muon, weight_decay=0),
                torch.optim.AdamW([dict(params=[model.emb.weight], weight_decay=0.1), dict(params=scales, weight_decay=0)], lr=a.lr, betas=(0.9, 0.95))]
    else:
        opts = [torch.optim.AdamW([dict(params=matrices + [model.emb.weight], weight_decay=0.1), dict(params=scales, weight_decay=0)], lr=a.lr, betas=(0.9, 0.95))]
    for o in opts:
        for g in o.param_groups:
            g["base"] = g["lr"]

    def batch():
        at = torch.randint(len(ids["train"]) - ctx - 1, (a.batch,))
        x = torch.stack([ids["train"][i:i + ctx + 1] for i in at]).to(where)
        return x[:, :-1], x[:, 1:]

    @torch.no_grad()
    def test():
        """Average loss on every held-out token, in blocks of 128."""
        model.eval()
        x = ids["val"][: a.test_tokens or len(ids["val"])]
        x = x[: (len(x) - 1) // ctx * ctx + 1]
        total = sum(F.cross_entropy(model(p.to(where)).flatten(0, 1), q.flatten().to(where), reduction="sum").item()
                    for p, q in zip(x[:-1].view(-1, ctx).split(32), x[1:].view(-1, ctx).split(32)))
        model.train()
        return total / (len(x) - 1)

    log, t0, run, best = [], time.time(), None, 9
    for step in range(1, a.steps + 1):
        f = min(step / 100, 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * step / a.steps)))  # warm up, then ease off
        for o in opts:
            for g in o.param_groups:
                g["lr"] = g["base"] * f
        x, y = batch()
        with torch.autocast(where, torch.bfloat16):
            out = model(x)
        loss = F.cross_entropy(out.float().flatten(0, 1), y.flatten())
        for o in opts:
            o.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for o in opts:
            o.step()
        run = loss.item() if run is None else 0.98 * run + 0.02 * loss.item()
        if step % a.every == 0 or step == a.steps:
            log.append(dict(step=step, train=round(run, 3), held_out=round(test(), 4), minutes=round((time.time() - t0) / 60, 1)))
            print(log[-1], flush=True)
            json.dump(log, open(a.log, "w"), indent=1)
            if log[-1]["held_out"] < best:
                best = log[-1]["held_out"]
                torch.save(dict(config=model.config, weights={k: v.cpu() for k, v in model.state_dict().items()}), a.out)
    print(tok.decode(model.cpu().write(tok.encode("Once upon a time there was a "), 120)))
