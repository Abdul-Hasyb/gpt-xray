"""Make sure the web version gives the same numbers as PyTorch on held-out text."""
import json
import subprocess

import torch

from gpt_xray.tokenizer import Tokenizer
from export_web import load

tok, model = Tokenizer.load("tokens.json"), load()
text = open("data/val.txt").read()
pieces = [text[i:i + 400] for i in range(2000, 2000 + 12 * 20000, 20000)]
rows = [tok.encode(p)[:90] for p in pieces]
out = subprocess.run(["node", "-e", """
const fs=require('fs'); (0,eval)(fs.readFileSync('web/gpt-xray.js','utf8'));
const m=new TinyGPT(JSON.parse(fs.readFileSync('web/model.json'))), job=JSON.parse(fs.readFileSync(0));
const t=performance.now(); let n=0;
const out=job.pieces.map(p=>{m.clear(); const ids=m.tok.encode(p).slice(0,90); return {ids, steps:ids.map(i=>{n++; const r=m.feed(i); return {s:[...r.scores], look:r.looks.map(l=>l.map(h=>[...h])), lens:r.lens.map(x=>TinyGPT.best(x,1)[0])}})}});
console.log(JSON.stringify({out, ms:(performance.now()-t)/n}));
"""], input=json.dumps(dict(pieces=pieces)), capture_output=True, text=True, check=True).stdout
web = json.loads(out)
gap = look_gap = same = lens_same = n = 0
for ids, w in zip(rows, web["out"]):
    assert ids == w["ids"], "the two tokenizers disagree"
    keep, lens = [], []
    with torch.no_grad():
        y = model(torch.tensor([ids]), keep, lens)[0]
    s = torch.tensor([x["s"] for x in w["steps"]])
    gap = max(gap, (y - s).abs().max().item())
    same += (y.argmax(-1) == s.argmax(-1)).sum().item()
    lens_same += sum((lens[l][0].argmax(-1) == torch.tensor([x["lens"][l] for x in w["steps"]])).sum().item() for l in range(4)) / 4
    for t, x in enumerate(w["steps"]):
        for l in range(4):
            look_gap = max(look_gap, (keep[l][0, :, t, :t + 1] - torch.tensor(x["look"][l])).abs().max().item())
    n += len(ids)
print(f"{n} tokens: largest score gap {gap:.5f}, largest attention gap {look_gap:.6f}, same favourite {same}/{n}, same favourite in every layer {lens_same:.0f}/{n}, {web['ms']:.1f} ms per token")
assert gap < 0.01 and same == n
