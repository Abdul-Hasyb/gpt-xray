"""Run with: python -m pytest tests"""
import shutil
import subprocess
from pathlib import Path

import pytest
import torch

from gpt_xray.model import TinyGPT
from gpt_xray.tokenizer import Tokenizer

ROOT = Path(__file__).resolve().parent.parent


def test_tokenizer_round_trip():
    text = "Once upon a time there lived a king who had three daughters. The youngest was so beautiful that the sun itself wondered."
    tok = Tokenizer.train(text * 3, 80)
    assert tok.decode(tok.encode(text)) == text
    assert len(tok.encode(text)) < len(text)  # it learned to glue letters together


def test_attention_only_looks_back():
    torch.manual_seed(0)
    model = TinyGPT(vocab=50, d=32, layers=2, heads=4, hidden=64, context=16).eval()
    ids = torch.randint(0, 50, (1, 12))
    keep, lens = [], []
    with torch.no_grad():
        out = model(ids, keep, lens)
    assert out.shape == (1, 12, 50)
    assert len(keep) == 2 and keep[0].shape == (1, 4, 12, 12)
    for look in keep:
        assert torch.allclose(look.sum(-1), torch.ones(1, 4, 12))  # each word shares out all of its attention
        assert look.triu(1).abs().max() == 0  # and none of it goes to words that come later
    assert torch.allclose(lens[-1], out)  # the guess after the last layer is the answer
    with torch.no_grad():
        changed = model(torch.cat([ids[:, :6], torch.randint(0, 50, (1, 6))], 1))
    assert torch.allclose(changed[:, :6], out[:, :6], atol=1e-5)  # later words cannot change earlier guesses


@pytest.mark.skipif(not shutil.which("node") or not (ROOT / "web/model.json").exists(), reason="needs node and python export_web.py")
def test_web_version_agrees_with_pytorch():
    subprocess.run(["python", "check_web.py"], cwd=ROOT, check=True)
