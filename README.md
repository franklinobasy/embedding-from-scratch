# Train an embedding model from scratch

The complete code and training data for a two-part series on franklinobasi.com:

1. [How to Train an Embedding Model From Scratch](https://franklinobasi.com/blog/train-embedding-model-from-scratch): training pairs, your own tokenizer, a small transformer encoder, InfoNCE loss with in-batch negatives, multi-GPU `all_gather`, and an honest test against BM25.
2. [Which GPUs Do You Need to Train an Embedding Model?](https://franklinobasi.com/blog/train-embedding-model-gpu-infrastructure): GPU memory per batch, GPU-hours per dataset, choosing a GPU, and a container and Kubernetes Job for 8 GPUs.

Everything here runs on a laptop CPU. No GPU and no API keys are needed.

## Quickstart

Requires Python 3.13.

```bash
git clone https://github.com/franklinobasy/embedding-from-scratch
cd embedding-from-scratch
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cd src

# 1. Score the included trained model and BM25 on the 1,000 test papers
python evaluate.py bm25 untrained ../checkpoints/bs64.pt

# 2. Train your own (about 13 minutes on 4 CPU cores)
python train.py --batch-size 64 --epochs 2 --out ../runs/bs64
python evaluate.py ../runs/bs64/checkpoint.pt
```

On Linux, `pip install torch` from PyPI downloads the CUDA build, which is several GB. On a machine without a GPU you can install the smaller CPU build first: `pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu`, then the rest of `requirements.txt`.

## Results to expect

Each test paper's title is the query; it must find its own abstract among 1,000. From the article:

| Method | Steps | recall@1 | recall@10 | MRR@10 |
|---|---|---|---|---|
| BM25 | none | 0.960 | 0.987 | 0.971 |
| Untrained encoder | 0 | 0.110 | 0.282 | 0.155 |
| Batch 16, 2 epochs | 2,744 | 0.568 | 0.800 | 0.643 |
| Batch 64, 2 epochs (`checkpoints/bs64.pt`) | 686 | 0.580 | 0.808 | 0.653 |
| Batch 256, 2 epochs | 170 | 0.538 | 0.773 | 0.611 |

Yes, BM25 wins. Titles repeat the rare words of their abstracts, and a 4.4M-parameter model trained for 13 minutes does not beat exact word matching on a task this lexical. Part 1 explains why, and what would change it. Your own training runs will land close to these numbers but not exactly on them: dropout and thread scheduling on CPU are not bit-for-bit reproducible.

## What is in the repo

| Path | What it does |
|---|---|
| `src/fetch_arxiv.py` | Downloads titles and abstracts from the arXiv API (only needed to rebuild the data) |
| `src/prepare.py` | Splits the papers into train and test and trains the WordPiece tokenizer |
| `src/model.py` | The encoder (3 layers, 192 dimensions, mean pooling) and the InfoNCE loss |
| `src/train.py` | Training loop: AdamW, warmup then cosine, gradient clipping, atomic checkpoints with resume, and `torchrun` support with a gradient-keeping `all_gather` |
| `src/evaluate.py` | recall@1, recall@10 and MRR@10 for BM25, an untrained model, and any checkpoints you pass |
| `src/verify_ddp.py` | Checks that 2 processes with `all_gather` give the same gradients as 1 process |
| `src/size.py` | GPU memory and GPU-hours calculator from Part 2 (standard library only) |
| `deploy/Dockerfile`, `deploy/job.yaml` | Container and Kubernetes Job for training on 8 GPUs |
| `data/` | Training and test data plus the trained tokenizer; see [data/README.md](data/README.md) for source and license |
| `checkpoints/bs64.pt` | Weights of the batch-64 model from the results table (weights only, 17 MB) |

## More things to try

```bash
cd src

# Multi-GPU loss check on CPU, with 2 processes
OMP_NUM_THREADS=1 torchrun --nproc_per_node=2 verify_ddp.py

# Train on 2 processes; the batch size is global and is split across them
OMP_NUM_THREADS=2 torchrun --nproc_per_node=2 train.py --batch-size 64 --epochs 2 --out ../runs/ddp

# Stop a run with Ctrl+C, then start the same command again: it resumes from the last checkpoint

# Size GPUs for a real run
python size.py
```

## Related

[fine-tune-embedding-model](https://github.com/franklinobasy/fine-tune-embedding-model) takes the other road on the same data: it fine-tunes a pretrained model (bge-small-en-v1.5) with sentence-transformers, and beats BM25 after 10 minutes on a CPU. Article: [How to Fine-Tune an Embedding Model on Your Own Data](https://franklinobasi.com/blog/fine-tune-embedding-model).

## License

Code: [MIT](LICENSE). Data: arXiv metadata, CC0 1.0; see [data/README.md](data/README.md).
