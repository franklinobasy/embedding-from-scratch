"""How much GPU memory and how many GPU-hours does an embedding model need?"""
GB = 1e9
GPUS = {  # memory GB, dense BF16 TFLOPS (NVIDIA lists 2x "with sparsity"), interconnect
    "L4":        (24, 121, "PCIe Gen4"),
    "A100 80GB": (80, 312, "NVLink 600 GB/s"),
    "H100 SXM":  (80, 989, "NVLink 900 GB/s"),
    "H200 SXM":  (141, 989, "NVLink 900 GB/s"),
}
MODELS = {  # layers, hidden, heads (BERT-style encoders, 32k vocab, 512 positions)
    "small (L12 H384)": (12, 384, 12),
    "base (L12 H768)":  (12, 768, 12),
    "large (L24 H1024)": (24, 1024, 16),
}
Q_LEN, D_LEN = 32, 256        # tokens per query and per document
MFU = 0.35                    # share of peak FLOPS a real training run reaches (assumption)

def params(L, h, vocab=32000, positions=512):
    embed = (vocab + positions) * h
    return embed, L * (12 * h * h + 13 * h)       # attention 4h^2 + MLP 8h^2, plus biases/norms

def states_bytes(n):          # bf16 weights + bf16 grads + fp32 master + Adam m and v
    return 16 * n

def activation_bytes_per_pair(L, h):
    # Korthikanti et al. 2022: 34*s*h bytes per layer per sequence with fused attention
    return L * 34 * h * (Q_LEN + D_LEN)

def flops_per_pair(L, h, n_layers_params):
    per_token = lambda s: 6 * n_layers_params + 6 * L * s * h   # forward + backward
    return Q_LEN * per_token(Q_LEN) + D_LEN * per_token(D_LEN)

print(f"{'model':18s} {'params':>8s} {'states':>8s} {'act/pair':>9s}  max pairs per GPU (90% of memory)")
for name, (L, h, a) in MODELS.items():
    e, t = params(L, h)
    s, act = states_bytes(e + t), activation_bytes_per_pair(L, h)
    fits = "  ".join(f"{g} {int((mem * GB * 0.9 - s) / act):,}" for g, (mem, _, _) in GPUS.items())
    print(f"{name:18s} {(e + t) / 1e6:7.0f}M {s / GB:7.1f}GB {act / 1e6:7.1f}MB  {fits}")

print(f"\nGPU-hours for one pass over the data at {MFU:.0%} of peak:")
print(f"{'model':18s} {'pairs':>6s}  " + "  ".join(f"{g:>10s}" for g in GPUS))
for name, (L, h, a) in MODELS.items():
    e, t = params(L, h)
    for pairs in (1e6, 100e6, 1e9):
        total = flops_per_pair(L, h, t) * pairs
        hours = [total / (tf * 1e12 * MFU) / 3600 for _, tf, _ in GPUS.values()]
        print(f"{name:18s} {pairs / 1e6:5.0f}M  " + "  ".join(f"{x:10,.2f}" for x in hours))
