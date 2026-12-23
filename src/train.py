"""Contrastive training with in-batch negatives. Runs on 1 CPU, 1 GPU or many GPUs (torchrun)."""
import argparse, json, math, os, random, time
import torch
import torch.distributed as dist
import torch.distributed.functional_collectives as fc
from tokenizers import Tokenizer
from model import Encoder, info_nce

p = argparse.ArgumentParser()
p.add_argument("--batch-size", type=int, default=128)    # global batch, split across ranks
p.add_argument("--epochs", type=float, default=3)
p.add_argument("--lr", type=float, default=5e-4)
p.add_argument("--temperature", type=float, default=0.05)
p.add_argument("--out", default="../runs/model")
p.add_argument("--save-every", type=int, default=200)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--data", default="../data")
args = p.parse_args()

distributed = "RANK" in os.environ                # set by torchrun
if distributed:
    dist.init_process_group("nccl" if torch.cuda.is_available() else "gloo")
rank, world = (dist.get_rank(), dist.get_world_size()) if distributed else (0, 1)
device = torch.device(f"cuda:{int(os.environ.get('LOCAL_RANK', 0))}" if torch.cuda.is_available() else "cpu")
torch.manual_seed(args.seed)

tok = Tokenizer.from_file(f"{args.data}/tokenizer.json")
with open(f"{args.data}/train.jsonl") as f:
    pairs = [json.loads(line) for line in f]

def encode(texts, max_len):
    ids = [tok.encode(t).ids[:max_len] for t in texts]
    width = max(len(x) for x in ids)
    batch = torch.zeros(len(ids), width, dtype=torch.long)
    for i, x in enumerate(ids):
        batch[i, :len(x)] = torch.tensor(x)
    return batch.to(device), (batch != 0).to(device)

local_bs = args.batch_size // world
steps_per_epoch = len(pairs) // args.batch_size
total_steps = int(steps_per_epoch * args.epochs)
warmup = max(1, total_steps // 10)

model = Encoder(tok.get_vocab_size()).to(device)
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / warmup,
            0.5 * (1 + math.cos(math.pi * min(1.0, max(0.0, s - warmup) / max(1, total_steps - warmup))))))

step, ckpt = 0, f"{args.out}/checkpoint.pt"
if os.path.exists(ckpt):                           # resume after a crash or spot preemption
    state = torch.load(ckpt, map_location=device)
    model.load_state_dict(state["model"]); opt.load_state_dict(state["opt"])
    sched.load_state_dict(state["sched"]); step = state["step"]
    if rank == 0: print(f"resumed at step {step}")
if distributed:
    model = torch.nn.parallel.DistributedDataParallel(model)

def batches(epoch):
    order = list(range(len(pairs)))
    random.Random(args.seed + epoch).shuffle(order)   # same order on every rank
    for b in range(steps_per_epoch):
        mine = order[b * args.batch_size:(b + 1) * args.batch_size][rank * local_bs:(rank + 1) * local_bs]
        yield [pairs[i]["title"] for i in mine], [pairs[i]["abstract"] for i in mine]

def gather(x):                                      # keeps gradients flowing to every rank
    return fc.all_gather_single(x, 0, dist.group.WORLD) if distributed else x

model.train(); start = time.time()
while step < total_steps:
    epoch, skip = divmod(step, steps_per_epoch)
    for b, (titles, abstracts) in enumerate(batches(epoch)):
        if b < skip:
            continue
        q, d = model(*encode(titles, 48)), model(*encode(abstracts, 128))
        q_all, d_all = gather(q), gather(d)
        offset = rank * local_bs
        loss = (info_nce(q, d_all, args.temperature, offset) +
                info_nce(d, q_all, args.temperature, offset)) / 2
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step(); step += 1
        if rank == 0 and (step % 50 == 0 or step == total_steps):
            print(f"step {step}/{total_steps} loss {loss.item():.3f} {time.time() - start:.0f}s", flush=True)
        if rank == 0 and (step % args.save_every == 0 or step == total_steps):
            os.makedirs(args.out, exist_ok=True)
            raw = model.module if distributed else model
            torch.save({"model": raw.state_dict(), "opt": opt.state_dict(),
                        "sched": sched.state_dict(), "step": step}, ckpt + ".tmp")
            os.replace(ckpt + ".tmp", ckpt)       # atomic: a crash never leaves half a file
        if step == total_steps:
            break
if distributed:
    dist.destroy_process_group()
