# GPT X-Ray — How It Was Built

> 🩻 The full story of GPT X-Ray: a small GPT trained from scratch, and a web page that shows what happens inside it as it writes. How the model is built, how it was trained and tested, what each attention head does, and the problems we hit. Built by Abdul Haseeb · [github.com/Abdul-Hasyb](https://github.com/Abdul-Hasyb)

**Contents**

- [What GPT X-Ray is](#what-gpt-x-ray-is)
- [How good it is](#how-good-it-is)
- [Tech stack](#tech-stack)
- [Big picture: how the parts connect](#big-picture-how-the-parts-connect)
- [Project tree](#project-tree)
- [How it works, step by step](#how-it-works-step-by-step)
- [What each head does](#what-each-head-does)
- [Keeping the test fair](#keeping-the-test-fair)
- [Problems we hit & how we fixed them](#problems-we-hit--how-we-fixed-them)
- [What I learned](#what-i-learned)
- [Running it](#running-it)
- [What's next](#whats-next)

## What GPT X-Ray is

A small GPT trained from scratch on 65 old children's books, and a web page that opens it up while it writes. Pick any word in its story to see:

- the odds it gave each possible next word,
- where each attention head looked,
- its guess after each layer, so you can watch the answer form.

Everything runs in the browser. The goal is to understand how a language model works by building one end to end: the tokenizer, the transformer, the training, and tools to look inside.

## How good it is

Scored on 117,376 pieces of text from paragraphs it never trained on. Perplexity is how many words the model is torn between, on average, when it guesses the next one. Lower is better.

| Model | Perplexity |
| --- | --- |
| Counting single words | 413.5 |
| Counting pairs of words | 59.2 |
| Counting runs of three | 29.8 |
| Counting runs of four | 28.0 |
| **GPT X-Ray** | **22.7** |

The counting models use absolute discounting and back off to shorter runs, a strong old-school baseline. The browser version stores one byte per weight and scores the same 22.7.

## Tech stack

| Layer | What we use | Why |
| --- | --- | --- |
| Tokenizer | Byte-pair encoding written from scratch, 1,024 pieces | To understand how text becomes the numbers a GPT reads |
| Model | A GPT in PyTorch: 4 layers, 4 heads, width 160 (1,373,600 weights) | Small enough to train on one processor core in under an hour |
| Modern parts | SwiGLU, RMSNorm, rotary positions, tied input and output weights | The same building blocks as today's large models |
| Training | AdamW, warm-up and cosine decay, bfloat16 | Standard, stable training |
| Browser | Plain JavaScript, one byte per weight | Every number inside the model can be shown live |
| Data | 65 public-domain books from Project Gutenberg, through GITenberg | Free to use, simple language for a small model |
| Tests | pytest (3 tests) | The tokenizer round-trips, attention only looks back, the browser matches PyTorch |

## Big picture: how the parts connect

```mermaid
flowchart TD
    B["65 books"] --> M["make_text.py: whole paragraphs, no repeats, held-out test blocks"]
    M --> T["Byte-pair tokenizer: 1,024 pieces"]
    T --> G["TinyGPT: 4 blocks of attention + SwiGLU"]
    G --> TR["train.py: 6,000 steps, 38 minutes"]
    TR --> S["study.py: perplexity, what each head does"]
    TR --> E["export_web.py: one byte per weight"]
    E --> W["Web page: writes a story and shows the odds, the attention and each layer's guess"]
```

## Project tree

```txt
gpt-xray/
├── gpt_xray/             ← the Python package
│   ├── tokenizer.py      ← byte-pair encoding from scratch
│   └── model.py          ← TinyGPT: RMSNorm, rotary attention, SwiGLU blocks
├── make_text.py          ← downloads the books and builds the data
├── train.py              ← training
├── study.py              ← the scores and the head study
├── export_web.py         ← web/model.json
├── check_web.py          ← the browser version must match PyTorch
├── tests/                ← 3 tests
├── results/              ← training.json, study.json
├── model.pt, tokens.json ← the trained model and tokenizer
└── web/                  ← index.html, gpt-xray.js, model.json
```

## How it works, step by step

### 1. The data

`make_text.py` downloads 65 books: fairy-tale collections, Oz, Alice, Nesbit, Kipling and others, one edition of each. It keeps whole paragraphs, drops exact repeats, and holds out every 60th block of 20 paragraphs for testing.

### 2. The tokenizer

Byte-pair encoding starts from single letters and keeps merging the most common neighbouring pair into a new piece, until there are 1,024 pieces. Common words become one piece; rare words are spelled from several.

### 3. The model

Each piece becomes a vector of 160 numbers. Four blocks follow, each with:

- **Attention** with 4 heads: every position looks back at earlier positions only, and rotary positions tell it how far back each one is.
- **SwiGLU** feed-forward (416 wide): the part that stores much of what the model knows.
- **RMSNorm** before each part, which keeps training stable.

The output reuses the input vectors (tied weights) to score all 1,024 pieces. Context: 128 pieces.

### 4. Training

6,000 steps of 24 × 128 pieces, which is 18.4 million pieces, about 2.6 passes over the 7.1 million training pieces. AdamW with learning rate 1.5e-3, warm-up and cosine decay, bfloat16. Held-out loss fell from 3.83 at step 500 to 3.12 at step 6,000. 38 minutes on one processor core.

### 5. Looking inside

The browser runs the same model and keeps every attention pattern and the guess after each layer (a "logit lens": the model's guess as if it stopped at that layer). `study.py` measures where each head looks and how much worse the model gets with that head switched off.

## What each head does

- Most heads look at the word just before, or 2 to 5 words back.
- Switching off any one head makes the model 0.5% to 3.4% more unsure. The heads in the last layer matter most: layer 4, head 2 is the most important (3.4%).
- None of the heads copies what followed a word the last time it appeared (an "induction head", a pattern big models learn). A model this small, trained this briefly, did not learn one.

## Keeping the test fair

- Test paragraphs come from held-out blocks of 20 paragraphs, so the model never saw the text around them either.
- 20 test paragraphs that also turn up in the training text (books repeat passages) were removed from the test.
- The browser version is checked against PyTorch with `check_web.py` and a test.

## Problems we hit & how we fixed them

| Problem | Cause | Fix |
| --- | --- | --- |
| Some old books contain racial slurs that were common in their time | The page writes text live, so the model could repeat them | Left out the 338 paragraphs that contain them |
| Some test paragraphs also appeared in the training text | The same passage appears in more than one book or edition | Removed those 20 paragraphs from the test |
| Would Muon train it faster than AdamW? | Muon is a newer optimizer that does well on small GPTs | Tried it on a short run: slightly better per step, but slower per minute on this processor, so AdamW stayed |
| Would one byte per weight change the scores? | Rounding every weight to one byte loses precision | Measured it: the same 22.7 perplexity, and `check_web.py` compares the outputs |

## What I learned

- How a GPT works from the bottom up: tokens, embeddings, attention, feed-forward, normalization, output.
- Why rotary positions, RMSNorm and SwiGLU are used in modern models.
- Perplexity, and why counting n-grams is the baseline to beat.
- Interpretability basics: attention patterns, the logit lens, ablating heads.
- Data cleaning matters for a model that writes: repeats, leaks and harmful text.

## Running it

```txt
pip install -r requirements.txt
python make_text.py      # downloads the books and builds data/
python train.py          # about 40 minutes on one processor core
python study.py          # the scores and what each head does
python export_web.py     # web/model.json
python check_web.py      # the browser version must match PyTorch
python -m pytest tests
python -m http.server -d web   # then open http://localhost:8000
```

The trained model (`model.pt`) and tokenizer (`tokens.json`) are included, so the web page works without training.

## What's next

1. Train longer or a bit larger and see whether an induction head appears.
2. Add a "steer it" control that turns one head off live on the page.
3. Train on Urdu stories with an Urdu tokenizer.
