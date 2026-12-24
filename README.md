# GPT X-Ray

A small GPT trained from scratch on 65 old children's books, and a web page that shows what happens inside it as it writes. Pick any word in its story to see the odds it gave each next word, where each attention head looked, and its guess after each layer.

**Live demo:** https://abdul-hasyb.github.io/ai-portfolio/gpt-xray/

**How it was built, step by step:** [docs/HOW-IT-WAS-BUILT.md](docs/HOW-IT-WAS-BUILT.md)

## How good it is

Scored on 117,376 pieces of text from paragraphs it never trained on. Perplexity is how many words the model is torn between, on average, when it guesses the next one. Lower is better.

| Model | Perplexity |
|---|---|
| Counting single words | 413.5 |
| Counting pairs of words | 59.2 |
| Counting runs of three | 29.8 |
| Counting runs of four | 28.0 |
| **GPT X-Ray** | **22.7** |

The counting models use absolute discounting and back off to shorter runs. The browser version stores one byte per weight and scores the same 22.7.

### What each head does

Most heads look at the word just before, or 2 to 5 words back. Switching off any one head makes the model 0.5% to 3.4% more unsure; the heads in the last layer matter most. None of the heads copies what followed a word the last time it appeared (an "induction head"): a model this small, trained this briefly, did not learn one. Details are in `results/study.json`.

## The model

- A byte-pair tokenizer written from scratch, with 1,024 pieces.
- 4 layers, 4 heads, width 160, SwiGLU feed-forward (416), RMSNorm, rotary positions, tied input and output weights, context of 128 pieces: 1,373,600 weights.
- Trained for 6,000 steps of 24 × 128 pieces (18.4 million, about 2.6 passes over the 7.1 million training pieces). AdamW, learning rate 1.5e-3 with warm-up and a cosine decay, bfloat16. 38 minutes on one processor core.
- Muon was tried on a short run. It was slightly better per step but slower per minute on this processor, so AdamW stayed.

## The data

`make_text.py` downloads 65 books from [GITenberg](https://github.com/GITenberg), which mirrors Project Gutenberg on GitHub: fairy-tale collections, Oz, Alice, Nesbit, Kipling and others, one edition of each. It then:

- keeps whole paragraphs, drops exact repeats, and leaves out 338 paragraphs with racial slurs that were common in books of that period, because the page writes text live;
- holds out every 60th block of 20 paragraphs for testing, minus 20 test paragraphs that also turn up in the training text.

## Run it

```
pip install -r requirements.txt
python make_text.py      # downloads the books and builds data/
python train.py          # about 40 minutes on one processor core
python study.py          # the scores above and what each head does
python export_web.py     # web/model.json
python check_web.py      # the browser version must match PyTorch
python -m pytest tests
python -m http.server -d web   # then open http://localhost:8000
```

The trained model (`model.pt`) and tokenizer (`tokens.json`) are included, so the web page and `check_web.py` work without training.

## Credits

Books from Project Gutenberg, which are in the public domain in the United States. Built with help from Claude.
