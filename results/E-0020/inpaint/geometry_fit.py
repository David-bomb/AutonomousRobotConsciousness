"""N01. Full train geometry provides labels only to this supervised trainer."""
from collections import defaultdict
import json

import numpy as np
from scipy import ndimage
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import breadth_first_order
import torch
from torch.nn import functional as F

from policy import edges
from policy_impl import channels
from runtime import HERE, LIMIT, bank, gpu_stats, restore, sha, write


class Scenes:
    def __init__(self, rows):
        self.rows = rows
        self.maps = []
        for row in rows:
            h, w = len(row["grid"]), len(row["grid"][0])
            full = np.frombuffer("".join(row["grid"]).encode("ascii"), np.uint8).reshape(h,w)
            a = int(np.flatnonzero(full == ord("A"))[0])
            b = int(np.flatnonzero(full == ord("B"))[0])
            self.maps.append((full, a, b))

    def sample(self, index, rng, augment):
        full, a, b = self.maps[index]
        h, w = full.shape
        opened = full.ravel() != ord("#")
        start, end, side1, side2 = edges(h, w)
        allowed = opened[start] & opened[end] & opened[side1] & opened[side2]
        s, e = start[allowed], end[allowed]
        adj = csr_matrix((np.ones(len(s), np.uint8), (s,e)),shape=(h*w,h*w))
        if rng.random() < .5:
            order, previous = breadth_first_order(adj, a)
            pos = int(rng.choice(order))
            path = [pos]
            while path[-1] != a:
                path.append(int(previous[path[-1]]))
            path.reverse()
            path = path[:int(rng.integers(1,len(path)+1))]
        else:
            path = [a]
            for _ in range(int(rng.integers(1,101))):
                site = path[-1]
                adjacents = adj.indices[adj.indptr[site]:adj.indptr[site+1]]
                if not len(adjacents):
                    break
                onward = adjacents[adjacents != path[-2]] if len(path)>1 else adjacents
                path.append(int(rng.choice(onward if len(onward) else adjacents)))
        centers = np.zeros((h,w),bool)
        centers.ravel()[path] = True
        visible = ndimage.maximum_filter(centers, size=3, mode="constant")
        if rng.random() < .5:
            y0, x0 = int(rng.integers(h)), int(rng.integers(w))
            visible[y0:y0+int(rng.integers(1,h+1)), x0:x0+int(rng.integers(1,w+1))] = False
        y,x = divmod(path[-1],w)
        visible[max(y-1,0):y+2, max(x-1,0):x+2] = True
        visible |= (full == ord("F")) | (full == ord("R"))
        cells = np.where(visible, full, ord("?")).astype(np.uint8)
        inputs = channels(cells,b)
        target = opened.reshape(h,w).astype(np.float32)
        mask = ~visible
        mask.ravel()[b] = False
        if augment:
            k = int(rng.integers(4))
            flip = bool(rng.integers(2))
            def transform(array):
                rotated = np.rot90(array,k,axes=(-2,-1))
                return np.ascontiguousarray(rotated[...,::-1] if flip else rotated)
            inputs,target,mask = (transform(v) for v in (inputs,target,mask))
        return inputs,target,mask


def pack(samples):
    height = max(v[1].shape[0] for v in samples)
    width = max(v[1].shape[1] for v in samples)
    x = np.zeros((len(samples),6,height,width),np.float32)
    y = np.zeros((len(samples),height,width),np.float32)
    mask = np.zeros_like(y)
    for i,(inputs,target,m) in enumerate(samples):
        h,w = target.shape
        x[i,:,:h,:w],y[i,:h,:w],mask[i,:h,:w] = inputs,target,m
    return tuple(torch.from_numpy(a).cuda() for a in (x,y,mask))


@torch.inference_mode()
def panel_score(net,panel,rows,out,step):
    families = defaultdict(lambda: np.zeros(7,np.float64))
    examples = []
    for case, snap, sample in panel:
        x,y,valid = sample
        pr = net.roads(torch.from_numpy(x)[None].cuda()).sigmoid()[0].cpu().numpy()
        truth = y.astype(bool)
        false_free = valid & ~truth & (pr >= .75)
        false_wall = valid & truth & (pr <= .25)
        freq_free = valid & truth
        freq_wall = valid & ~truth
        values = np.array([np.square(pr-y)[valid].sum(), valid.sum(), false_free.sum(),
                           false_wall.sum(), freq_wall.sum(), freq_free.sum(), (valid & (pr >= .75)).sum()])
        family = rows[case]["family"]
        families[family] += values
        # The panel is fixed. Keep map-level diagnostics and an explicit coordinate witness.
        write(out, "panel.jsonl", dict(step=step,name=rows[case]["name"],family=family,snapshot=snap,
                                      cells=int(values[1]),squared_error=float(values[0]),
                                      false_free=int(values[2]),false_wall=int(values[3])))
        if len(examples) < 60 and (false_free.any() or false_wall.any()):
            for label,flag in (("false_free",false_free),("false_wall",false_wall)):
                pts = np.argwhere(flag)
                if len(pts):
                    cy,cx = pts[0]
                    examples.append(dict(step=step,kind=label,name=rows[case]["name"],family=family,
                                         snapshot=snap,x=int(cx),y=int(cy),p=float(pr[cy,cx])))
    for row in examples:
        write(out,"false_examples.jsonl",row)
    def metrics(v):
        return dict(brier=float(v[0]/max(1,v[1])), cells=int(v[1]), false_free=int(v[2]),
                    false_wall=int(v[3]), walls=int(v[4]), roads=int(v[5]), confident_free=int(v[6]))
    score = dict(step=step, all=metrics(sum(families.values())),
                 by_family={f:metrics(v) for f,v in families.items()})
    write(out,"brier.jsonl",score)
    print("Brier",step,score["all"],flush=True)
    return score["all"]["brier"]


def fit(out):
    net = restore(HERE / "runs/N00/initial.pt").cuda()
    scenes = Scenes(bank("train")+bank("extra"))
    dev = Scenes(bank("dev"))
    panel_rng = np.random.default_rng(20472)
    panel = [(i,j,dev.sample(i,panel_rng,False)) for i in range(len(dev.maps)) for j in range(4)]
    panel_score(net,panel,dev.rows,out,0)
    rng = np.random.default_rng(20471)
    optimizer = torch.optim.AdamW(net.roads.parameters(),lr=.002,weight_decay=.0001)
    best = None
    for step in range(1,1801):
        ids = rng.integers(len(scenes.maps),size=8)
        x,y,m = pack([scenes.sample(i,rng,True) for i in ids])
        logits = net.roads(x)
        loss = (F.binary_cross_entropy_with_logits(logits,y,reduction="none")*m).sum()/m.sum().clamp_min(1)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        write(out,"geometry_train.jsonl",dict(step=step,loss=float(loss.detach()),maps=ids.tolist()))
        if step in (1,600,1200,1800):
            stats = gpu_stats()
            write(out,"gpu.jsonl",dict(step=step,**stats))
            if stats["reserved"] >= LIMIT:
                raise RuntimeError("geometry process exceeded registered memory")
        if step in (600,1200,1800):
            path = out / f"roads-{step}.pt"
            torch.save(net.state_dict(),path)
            score = panel_score(net,panel,dev.rows,out,step)
            if best is None or score < best:
                best = score
                (out / "geometry.pt").write_bytes(path.read_bytes())
                (out / "selected.json").write_text(json.dumps(dict(step=step,brier=score,
                    weights=sha(path))),encoding="utf-8")

