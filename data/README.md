# Data

| File | What it is |
|---|---|
| `train.jsonl` | 21,967 arXiv papers used for training, one JSON object per line |
| `test.jsonl` | 1,000 held-out papers used for evaluation |
| `tokenizer.json` | WordPiece tokenizer (16k vocabulary) trained on `train.jsonl` by `src/prepare.py` |

Each line has `id`, `category`, `title` and `abstract`. The title is the query and the abstract is the document it should retrieve.

## Source and license

Titles and abstracts were downloaded from the [arXiv API](https://info.arxiv.org/help/api/index.html) on 23 December 2026 by `src/fetch_arxiv.py` (the newest papers in cs.CL, cs.IR, cs.LG, cs.DB, physics.chem-ph and eess.SY; see the script for the exact query).

They are arXiv descriptive metadata, which arXiv releases under the [CC0 1.0 Universal Public Domain Dedication](https://info.arxiv.org/help/license/index.html). No paper full text is included. This project is not endorsed by arXiv.

## Rebuilding the data

```bash
cd src
python fetch_arxiv.py   # writes data/arxiv.jsonl, takes a while because of arXiv's rate limits
python prepare.py       # splits it into train/test and trains the tokenizer
```

arXiv keeps adding papers, so a fresh download will not match these files exactly. Use the files here to reproduce the published numbers.
