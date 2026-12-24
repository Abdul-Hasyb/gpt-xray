"""Byte-pair encoding from scratch: start with letters, keep gluing the most common neighbours."""
import json
import re
from collections import Counter

SPLIT = re.compile(r" ?[A-Za-z']+| ?[0-9]+| ?[^\sA-Za-z0-9']+|\s")


class Tokenizer:
    def __init__(self, pieces, merges):
        self.pieces, self.merges = pieces, [tuple(m) for m in merges]
        self.id = {p: i for i, p in enumerate(pieces)}
        self.rank = {m: i for i, m in enumerate(self.merges)}
        self.memo = {}

    @classmethod
    def train(cls, text, size):
        words = Counter(SPLIT.findall(text))
        split = {w: list(w) for w in words}
        pieces = sorted({c for w in words for c in w})
        merges, where, count = [], {}, Counter()
        for w, n in words.items():
            for pair in zip(split[w], split[w][1:]):
                count[pair] += n
                where.setdefault(pair, set()).add(w)
        while len(pieces) < size:
            (a, b), n = max(count.items(), key=lambda x: (x[1], x[0]))
            if n < 2:
                break
            merges.append((a, b))
            pieces.append(a + b)
            for w in list(where[(a, b)]):
                old, new, i = split[w], [], 0
                while i < len(old):
                    if i + 1 < len(old) and old[i] == a and old[i + 1] == b:
                        new.append(a + b)
                        i += 2
                    else:
                        new.append(old[i])
                        i += 1
                for pair in zip(old, old[1:]):
                    count[pair] -= words[w]
                    where[pair].discard(w)
                for pair in zip(new, new[1:]):
                    count[pair] += words[w]
                    where.setdefault(pair, set()).add(w)
                split[w] = new
            count = +count
        return cls(pieces, merges)

    def word(self, w):
        if w not in self.memo:
            parts = [c for c in w if c in self.id]
            while len(parts) > 1:
                best = min(range(len(parts) - 1), key=lambda i: self.rank.get((parts[i], parts[i + 1]), 1e9))
                if (parts[best], parts[best + 1]) not in self.rank:
                    break
                parts[best:best + 2] = [parts[best] + parts[best + 1]]
            self.memo[w] = [self.id[p] for p in parts]
        return self.memo[w]

    def encode(self, text):
        return [i for w in SPLIT.findall(text) for i in self.word(w)]

    def decode(self, ids):
        return "".join(self.pieces[i] for i in ids)

    def save(self, path):
        json.dump(dict(pieces=self.pieces, merges=self.merges), open(path, "w"))

    @classmethod
    def load(cls, path):
        d = json.load(open(path))
        return cls(d["pieces"], d["merges"])
