"""Check that 2 ranks x 4 pairs with all_gather give the same gradients as 1 process x 8 pairs."""
import torch, torch.distributed as dist, torch.distributed.functional_collectives as fc
from model import Encoder, info_nce

dist.init_process_group("gloo")
rank, world = dist.get_rank(), dist.get_world_size()
torch.manual_seed(0)
q_ids, d_ids = torch.randint(1, 16000, (8, 12)), torch.randint(1, 16000, (8, 40))

def loss(model, q_ids, d_ids, gather, offset=0):
    q, d = model(q_ids, q_ids != 0), model(d_ids, d_ids != 0)
    q_all = fc.all_gather_single(q, 0, dist.group.WORLD) if gather else q
    d_all = fc.all_gather_single(d, 0, dist.group.WORLD) if gather else d
    return (info_nce(q, d_all, offset=offset) + info_nce(d, q_all, offset=offset)) / 2

def grads(gather, local):
    torch.manual_seed(1)
    model = Encoder(16000, dropout=0.0)
    if local:                                   # every rank sees all 8 pairs, no DDP
        loss(model, q_ids, d_ids, gather=False).backward()
        return torch.cat([p.grad.flatten() for p in model.parameters()])
    ddp = torch.nn.parallel.DistributedDataParallel(model)
    n = 8 // world
    mine = slice(rank * n, (rank + 1) * n)
    loss(ddp, q_ids[mine], d_ids[mine], gather, offset=rank * n if gather else 0).backward()
    return torch.cat([p.grad.flatten() for p in model.parameters()])

reference = grads(gather=False, local=True)
for gather in (True, False):
    diff = (grads(gather, local=False) - reference).abs().max().item()
    if rank == 0:
        print(f"all_gather={gather}: max gradient difference vs single process = {diff:.2e}")
dist.destroy_process_group()
