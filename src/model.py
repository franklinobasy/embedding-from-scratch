"""A small transformer encoder that turns text into a unit-length vector."""
import torch
import torch.nn as nn
import torch.nn.functional as F

class Encoder(nn.Module):
    def __init__(self, vocab_size, dim=192, layers=3, heads=4, max_len=128, dropout=0.1):
        super().__init__()
        self.tokens = nn.Embedding(vocab_size, dim, padding_idx=0)
        self.positions = nn.Embedding(max_len, dim)
        block = nn.TransformerEncoderLayer(dim, heads, 4 * dim, dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(block, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)

    def forward(self, ids, mask):               # mask: True for real tokens
        x = self.tokens(ids) + self.positions(torch.arange(ids.size(1), device=ids.device))
        x = self.norm(self.blocks(x, src_key_padding_mask=~mask))
        m = mask.unsqueeze(-1).to(x.dtype)
        pooled = (x * m).sum(1) / m.sum(1).clamp(min=1)   # mean over real tokens
        return F.normalize(pooled, dim=-1)                 # cosine = dot product

def info_nce(q, d, temperature=0.05, offset=0):
    """Symmetric InfoNCE: each query must pick its own document out of all of them.
    q: local queries; d: all documents (after all_gather); offset: index of local block."""
    labels = torch.arange(q.size(0), device=q.device) + offset
    return F.cross_entropy(q @ d.T / temperature, labels)

if __name__ == "__main__":
    model = Encoder(vocab_size=16000)
    total = sum(p.numel() for p in model.parameters())
    embed = model.tokens.weight.numel() + model.positions.weight.numel()
    print(f"parameters: {total:,} (embeddings {embed:,}, transformer {total - embed:,})")
