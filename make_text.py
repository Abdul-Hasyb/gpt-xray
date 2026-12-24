"""Fetch out-of-copyright children's books (Project Gutenberg, mirrored on GitHub by GITenberg) and clean them."""
import re
import subprocess
from pathlib import Path

BOOKS = """Grimms-Fairy-Tales_2591 Andersen-s-Fairy-Tales_1597 The-Blue-Fairy-Book_503 The-Red-Fairy-Book_540 The-Green-Fairy-Book_7277
The-Yellow-Fairy-Book_640 The-Violet-Fairy-Book_641 The-Crimson-Fairy-Book_2435 The-Brown-Fairy-Book_3282 The-Orange-Fairy-Book_3027
The-Lilac-Fairy-Book_3454 The-Pink-Fairy-Book_5615 The-Grey-Fairy-Book_6746 The-Olive-Fairy-Book_27826 English-Fairy-Tales_7439
More-English-Fairy-Tales_14241 Celtic-Fairy-Tales_7885 More-Celtic-Fairy-Tales_34453 Indian-Fairy-Tales_7128 Japanese-Fairy-Tales_4018
Irish-Fairy-Tales_2892 Old-Peter-s-Russian-Tales_16981 Europa-s-Fairy-Book_26019 Tales-of-Wonder_13821 The-Arabian-Nights-Entertainments_128
The-Happy-Prince-and-Other-Tales_902 A-House-of-Pomegranates_873 The-Wonderful-Wizard-of-Oz_55 The-Marvelous-Land-of-Oz_54 Ozma-of-Oz_486
Dorothy-and-the-Wizard-in-Oz_420 The-Road-to-Oz_485 The-Emerald-City-of-Oz_517 The-Patchwork-Girl-of-Oz_955 Tik-Tok-of-Oz_956
The-Scarecrow-of-Oz_957 The-Lost-Princess-of-Oz_959 The-Magic-of-Oz_419 American-Fairy-Tales_4357 The-Sea-Fairies_4358
The-Life-and-Adventures-of-Santa-Claus_520 Alice-s-Adventures-in-Wonderland_11 Through-the-Looking-Glass_12 Peter-Pan_16 Just-So-Stories_2781
The-Adventures-of-Pinocchio_500 The-Jungle-Book_236 The-Second-Jungle-Book_1937 The-Secret-Garden_113 The-Wind-in-the-Willows_289
Five-Children-and-It_778 The-Phoenix-and-the-Carpet_836 The-Story-of-the-Amulet_837 The-Enchanted-Castle_3536 The-Railway-Children_1874
The-Magic-City_20606 The-Book-of-Dragons_23661 The-Princess-and-the-Goblin_708 The-Princess-and-Curdie_709 At-the-Back-of-the-North-Wind_225
Black-Beauty_271 Heidi_1448 The-Wonderful-Adventures-of-Nils_10935 Rewards-and-Fairies_556 Puck-of-Pook-s-Hill_557""".split()
SWAPS = {"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2014": "--", "\u2013": "-", "\u2026": "...", "\u00e9": "e", "\u00e8": "e", "\u00ea": "e", "\u00ef": "i", "\u00e6": "ae", "\u0153": "oe"}
# Slurs that turn up in books of this period. The demo writes text live, so paragraphs with them are left out.
SLURS = re.compile(r"\b(nigg\w*|negro\w*|redskin\w*|piccaninn\w*|dark(?:ey|y|ie|ies)|squaws?|chinam[ae]n|half-breeds?|mulatto\w*|hottentots?|coolies?|japs?|injuns?|golliwogs?|savages)\b", re.I)


def clean(raw):
    start, end = re.search(r"\*\*\* ?START OF.*?\*\*\*", raw, re.S), re.search(r"\*\*\* ?END OF", raw)
    text = raw[start.end() if start else 0:end.start() if end else len(raw)].replace("\r", "")
    for a, b in SWAPS.items():
        text = text.replace(a, b)
    text = re.sub(r"\[[^\]]*\]|_", "", text.encode("ascii", "ignore").decode())
    keep = []
    for p in re.split(r"\n\s*\n", text):
        p = " ".join(p.split())
        if len(p) > 60 and p[-1] in ".!?'\":" and not p.isupper() and "Gutenberg" not in p:
            keep.append(p)
    return keep[4:]  # the first few are usually title pages


def shingles(p, n=10):
    w = p.lower().split()
    return {hash(tuple(w[i:i + n])) for i in range(len(w) - n + 1)}


if __name__ == "__main__":
    books, out, seen, dropped = Path("data/books"), [], set(), 0
    books.mkdir(parents=True, exist_ok=True)
    for repo in BOOKS:
        if not (books / repo).exists():
            subprocess.run(["git", "clone", "-q", "--depth", "1", f"https://github.com/GITenberg/{repo}", str(books / repo)], check=True)
        n = repo.rsplit("_", 1)[1]
        path = next(books / repo / f for f in (f"{n}-0.txt", f"{n}.txt", f"{n}-8.txt") if (books / repo / f).exists())
        for p in clean(path.read_text(encoding="utf8", errors="ignore")):
            if SLURS.search(p) or p in seen:
                dropped += 1
                continue
            seen.add(p)
            out.append(p)
    # every 60th group of 20 paragraphs is kept aside to test on
    blocks = [out[i:i + 20] for i in range(0, len(out), 20)]
    train = [p for i, b in enumerate(blocks) if i % 60 for p in b]
    known = set().union(*map(shingles, train))
    val = [p for b in blocks[::60] for p in b]
    clean_val = [p for p in val if len(shingles(p) & known) <= 0.2 * max(1, len(shingles(p)))]  # nothing the model could have read
    for split, chosen in (("train", train), ("val", clean_val)):
        Path(f"data/{split}.txt").write_text("\n".join(chosen))
    print(f"{len(BOOKS)} books, {len(out):,} paragraphs, {dropped} left out, {len(val) - len(clean_val)} test paragraphs also found in training text")
