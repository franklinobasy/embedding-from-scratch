"""Title -> abstract retrieval on 1,000 held-out papers: recall@1, recall@10, MRR@10."""
import json, re, sys
import numpy as np
import torch
from rank_bm25 import BM25Okapi
from tokenizers import Tokenizer
from model import Encoder

with open("../data/test.jsonl") as f:
    test = [json.loads(line) for line in f]
titles, abstracts = [p["title"] for p in test], [p["abstract"] for p in test]

def scores_to_metrics(scores):                       # scores[i, j]: query i vs doc j
    rank = (scores > scores.diag().unsqueeze(1)).sum(1)  # how many docs beat the right one
    return {"recall@1": (rank < 1).float().mean().item(),
            "recall@10": (rank < 10).float().mean().item(),
            "mrr@10": torch.where(rank < 10, 1.0 / (rank + 1), 0.0).mean().item()}

def words(text):
    return re.findall(r"\w+", text.lower())

def bm25():
    index = BM25Okapi([words(a) for a in abstracts])
    return torch.from_numpy(np.array([index.get_scores(words(t)) for t in titles]))

@torch.no_grad()
def dense(checkpoint):
    tok = Tokenizer.from_file("../data/tokenizer.json")
    model = Encoder(tok.get_vocab_size())
    if checkpoint != "untrained":
        model.load_state_dict(torch.load(checkpoint)["model"])
    model.eval()
    def embed(texts, max_len):
        out = []
        for i in range(0, len(texts), 256):
            ids = [tok.encode(t).ids[:max_len] for t in texts[i:i + 256]]
            batch = torch.zeros(len(ids), max(map(len, ids)), dtype=torch.long)
            for j, x in enumerate(ids):
                batch[j, :len(x)] = torch.tensor(x)
            out.append(model(batch, batch != 0))
        return torch.cat(out)
    return embed(titles, 48) @ embed(abstracts, 128).T

torch.manual_seed(0)
for name in sys.argv[1:]:
    m = scores_to_metrics(bm25() if name == "bm25" else dense(name))
    print(f"{name:32s} " + "  ".join(f"{k} {v:.3f}" for k, v in m.items()))
