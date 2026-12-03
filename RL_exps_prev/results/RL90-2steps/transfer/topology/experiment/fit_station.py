from common import *
import torch, argparse
from torch import nn
from torch.nn import functional as F

class SiteModel(nn.Module):

    def __init__(self, dim):
        super().__init__()
        self.a = nn.Linear(dim, 64)
        self.b = nn.Linear(64, 40)
        self.pool = nn.Linear(64, 40, bias=False)
        self.c = nn.Linear(40, 4)

    def forward(self, x):
        h = torch.tanh(self.a(x))
        z = torch.tanh(self.b(h) + self.pool(h.mean(1))[:, None, :])
        return self.c(z)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--source', required=True)
    ap.add_argument('--output', required=True)
    ap.add_argument('--steps', type=int, default=1050)
    ap.add_argument('--without-stock', action='store_true')
    a = ap.parse_args()
    folder = HERE / a.source
    files = sorted(folder.glob('block-*.npz'))
    data = {k: [] for k in ['x', 'labels', 'ids', 't']}
    for f in files:
        with np.load(f) as z:
            for k in data:
                data[k].append(z[k])
    d = {k: np.concatenate(x) for k, x in data.items()}
    ids = d['ids']
    allrows = bank('large')
    fit = np.array([int(r['geometry'][:8], 16) % 8 != 1 for r in allrows])[ids]
    train = np.flatnonzero(fit)
    valid = np.flatnonzero(~fit)
    x = d['x'].astype('f4')
    drop = [8, 9, 10, 11, 16, 17, 18, 19, 20, 63, 64, 65, 66, 67] if a.without_stock else []
    x[:, :, drop] = 0.0
    mean = x[fit].mean(axis=(0, 1))
    std = np.maximum(0.08, x[fit].std(axis=(0, 1)))
    x = torch.tensor(np.clip((x - mean) / std, -6, 6))
    y = torch.tensor(d['labels'])
    torch.set_num_threads(1)
    torch.manual_seed(4319827)
    m = SiteModel(x.shape[-1])
    opt = torch.optim.AdamW(m.parameters(), lr=0.0013, weight_decay=0.003)
    logs = []
    tiers = [(slice(0, 2), 0, 0.45), (slice(2, 4), 0, 0.45), (slice(0, 4), 1, 1.0), (slice(0, 4), 2, 0.55), (slice(0, 5), 3, 1.0)]

    def losses(z, t):
        loss = 0.0
        for span, k, weight in tiers:
            target = t[:, span, k]
            use = target.sum(1) > 0
            loss += weight * (-(target[use] * z[use, span, k].log_softmax(1)).sum(1)).mean()
        return loss
    for step in range(a.steps):
        b = train[torch.randint(len(train), (256,)).numpy()]
        loss = losses(m(x[b]), y[b])
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(), 3.0)
        opt.step()
        if step % 150 == 149:
            logs.append([step + 1, float(loss.detach())])
    stats = {}
    with torch.no_grad():
        for tag, index in [('all', valid), ('start', valid[d['t'][valid] == 0]), ('later', valid[d['t'][valid] > 0])]:
            z = m(x[index])
            t = y[index]
            items = []
            for span, k, _ in tiers:
                tar = t[:, span, k]
                ok = tar.sum(1) > 0
                best = z[:, span, k].argmax(1)
                items.append(float((tar[torch.arange(len(tar)), best][ok] > 0).float().mean()))
            stats[tag] = [len(index), items]
    file = HERE / a.output
    arr = lambda z: z.detach().numpy()
    np.savez(file, mean=mean, std=std, a=arr(m.a.weight).T, ab=arr(m.a.bias), b=arr(m.b.weight).T, bb=arr(m.b.bias), pool=arr(m.pool.weight).T, c=arr(m.c.weight).T, cb=arr(m.c.bias), **{'drop': np.array(drop, dtype='i4')} if drop else {})
    write(file.with_suffix('.json'), {'samples': len(ids), 'maps': len(set(ids)), 'geometry_holdout': stats, 'without_stock': a.without_stock, 'removed_features': drop, 'columns': ['closer fuel', 'closer repair', 'first witness', 'second witness', 'optimal first contact'], 'seed': 4319827, 'steps': a.steps, 'loss': logs, 'weights': hashlib.sha256(file.read_bytes()).hexdigest()})
    print(stats, flush=True)
if __name__ == '__main__':
    main()
