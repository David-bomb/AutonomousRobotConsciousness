from common import *
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
import argparse

def stack(folder, limit=None):
    groups = {k: [] for k in ['x', 'mask', 'labels', 'own', 'info', 'grad']}
    maps = []
    names = json.loads((folder / 'bank.json').read_bytes())['maps']
    for name, _ in names[:limit]:
        f = folder / (name + '.npz')
        with np.load(f) as p:
            if 'x' not in p:
                continue
            for k, v in groups.items():
                v.append(p[k])
            maps.extend([str(p['geometry'])] * len(p['x']))
    return ({k: np.concatenate(v) for k, v in groups.items()}, np.array(maps))

class Head(nn.Module):

    def __init__(self, dim):
        super().__init__()
        self.a = nn.Linear(dim, 40)
        self.b = nn.Linear(40, 28)
        self.pool = nn.Linear(40, 28, bias=False)
        self.c = nn.Linear(28, 5)

    def forward(self, x, m):
        a = torch.tanh(self.a(x))
        summary = (a * m[:, :, None]).sum(1) / m.sum(1, keepdim=True)
        h = torch.tanh(self.b(a) + self.pool(summary)[:, None, :])
        return self.c(h)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--source', required=True)
    ap.add_argument('--output', required=True)
    ap.add_argument('--steps', type=int, default=450)
    ap.add_argument('--seed', type=int, default=720189)
    ap.add_argument('--limit', type=int)
    a = ap.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    v, maps = stack(HERE / a.source, a.limit)
    mask = v['mask']
    q = v['labels']
    vi = q < 10 ** 8
    keep = vi.any(1) & (mask.sum(1) > 1)
    x = v['x'][keep].astype('f4')
    m = torch.tensor(mask[keep])
    vi = torch.tensor(vi[keep])
    q = torch.tensor(q[keep])
    best = vi & (q == q.min(1, keepdim=True).values)
    owner = torch.tensor(v['own'][keep]).long()
    gradient = torch.tensor((v['grad'][keep] == 0).astype('f4'))
    rows = torch.arange(len(x))
    maps = maps[keep]
    fit = np.array([int(g[:8], 16) % 8 != 1 for g in maps])
    mean = x[fit[:, None] & m.numpy()].mean(0)
    std = np.maximum(0.1, x[fit[:, None] & m.numpy()].std(0))
    x = torch.tensor(np.clip((x - mean) / std, -5, 5))
    danger = ~vi[rows, owner]
    other = ~best[rows, owner]
    groups = [torch.from_numpy(np.flatnonzero(z)) for z in [fit, fit & other.numpy(), fit & danger.numpy(), fit & (~vi & m).any(1).numpy()]]
    model = Head(x.shape[-1])
    opt = torch.optim.AdamW(model.parameters(), lr=0.0014, weight_decay=0.003)
    log = []
    for step in range(a.steps):
        ids = torch.cat([g[torch.randint(len(g), (k,))] for g, k in zip(groups, (144, 64, 32, 32)) if len(g)])
        legal = m[ids]
        z = model(x[ids], legal)
        win = best[ids]
        valid = vi[ids]
        target = win.float() / win.sum(1, keepdim=True)
        rank = z[:, :, 0].masked_fill(~legal, -10000.0)
        lrank = -(target * rank.log_softmax(1)).sum(1).mean()
        lv = F.binary_cross_entropy_with_logits(z[:, :, 1][legal], valid[legal].float())
        lg = F.binary_cross_entropy_with_logits(z[:, :, 2:4][legal], gradient[ids][legal])
        rel = (q[ids] - q[ids].min(1, keepdim=True).values).clamp(0, 20).float() / 5
        reg = F.smooth_l1_loss(z[:, :, 4][valid], rel[valid])
        loss = lrank + lv + 0.55 * lg + 0.28 * reg
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 3.0)
        opt.step()
        if step % 75 == 74:
            log.append([step + 1, float(loss.detach())])
    val = torch.tensor(~fit)
    correct = {}
    with torch.no_grad():
        z = model(x[val], m[val])
        scores = (z[:, :, 0] + z[:, :, 1] * 0.65 - z[:, :, 4] * 0.4).masked_fill(~m[val], -10000.0)
        choice = scores.argmax(1)
        index = torch.arange(len(choice))
        correct = dict(states=int(val.sum()), wave4_best=int(best[val][index, owner[val]].sum()), student_best=int(best[val][index, choice].sum()), wave4_viable=int(vi[val][index, owner[val]].sum()), student_viable=int(vi[val][index, choice].sum()))
    arr = lambda t: t.detach().cpu().numpy()
    file = HERE / a.output
    np.savez(file, mean=mean, std=std, w0=arr(model.a.weight).T, b0=arr(model.a.bias), w1=arr(model.b.weight).T, b1=arr(model.b.bias), pool=arr(model.pool.weight).T, w2=arr(model.c.weight).T, b2=arr(model.c.bias))
    write(file.with_suffix('.json'), {'features': x.shape[-1], 'states': len(x), 'maps': len(set(maps)), 'danger': int(danger.sum()), 'groups': [len(g) for g in groups], 'validation': correct, 'seed': a.seed, 'steps': a.steps, 'loss': log, 'hash': hashlib.sha256(file.read_bytes()).hexdigest(), 'input': a.source, 'limit': a.limit})
    print(correct, log, flush=True)
if __name__ == '__main__':
    main()
