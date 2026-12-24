"""Pack the model into one small file the web page can load: one byte per weight, with a scale for every row."""
import base64
import json

import numpy as np
import torch

from gpt_xray.model import TinyGPT
from gpt_xray.tokenizer import Tokenizer

b64 = lambda a: base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


def small(t):
    a = t.numpy() if t.dim() > 1 else t.numpy()[None]
    scale = np.abs(a).max(1, keepdims=True) / 127 + 1e-12
    q = np.round(a / scale).astype(np.int8)
    return dict(shape=list(t.shape), data=b64(q), scale=b64(scale[:, 0].astype(np.float32))), torch.tensor((q * scale.astype(np.float32)).reshape(t.shape))


def load(path="model.pt", rounded=True):
    """The model as the web page sees it (rounded=True) or as it was trained."""
    saved = torch.load(path, weights_only=True)
    model = TinyGPT(**saved["config"])
    model.load_state_dict({k: small(v)[1] if rounded else v for k, v in saved["weights"].items()})
    return model.eval()


if __name__ == "__main__":
    import sys
    saved, tok = torch.load(sys.argv[1] if len(sys.argv) > 1 else "model.pt", weights_only=True), Tokenizer.load("tokens.json")
    json.dump(dict(config=saved["config"], pieces=tok.pieces, merges=tok.merges, weights={k: small(v)[0] for k, v in saved["weights"].items()}),
              open("web/model.json", "w"))
