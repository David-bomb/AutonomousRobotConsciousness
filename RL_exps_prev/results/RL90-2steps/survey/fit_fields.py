"""Fit per-cell route fields, adjacent direction probabilities and resource-robust returns."""
import argparse
from hashlib import sha256
import json
import numpy as np
import torch
from torch.nn import functional as F

from collect_fields import FOLDER, RECORD
from directional import action_map, rotate
from field_policy import HERE, RouteFields
from spatial_model import SIDE, WIDTH


def objective(net, examples, symmetry, device):
    batch = torch.from_numpy(examples).to(device)
    fields = batch[:,WIDTH:-24].reshape(-1,SIDE,SIDE).long()
    costs = batch[:,-24:].reshape(-1,8,3).long()
    legal = costs[:,:,0] < 255
    if symmetry & 1:
        fields = fields.transpose(1,2)
    if symmetry & 2:
        fields = fields.flip([2])
    if symmetry & 4:
        fields = fields.flip([1])
    flags = torch.arange(6,device=device)[None,:,None,None]
    target = ((fields[:,None] >> flags)&1).float()
    maps, edges = net(rotate(batch[:,:WIDTH],symmetry))
    perm = action_map(symmetry)
    edges = edges[:,perm]
    positive_weight = maps.new_tensor([1.,7.,7.,7.,5.,5.])[None,:,None,None]
    dense = F.binary_cross_entropy_with_logits(maps,target,pos_weight=positive_weight)
    adjacent = maps[:,:,SIDE//2+net.v,SIDE//2+net.u].transpose(1,2)[:,perm,1:4]
    gradients = target[:,:,SIDE//2+net.v,SIDE//2+net.u].transpose(1,2)[:,perm,1:4]
    direction = F.binary_cross_entropy_with_logits(adjacent[legal], gradients[legal])
    survives = costs < 200
    optimal = survives & (costs == costs.amin(1,keepdim=True))
    outcomes = torch.cat([survives, optimal], 2).float()
    task = F.binary_cross_entropy_with_logits(edges[legal], outcomes[legal])
    logits = edges[:,:,3].masked_fill(~legal,-1.e5).log_softmax(1)
    positive = optimal[:,:,0].any(1)
    preference = -(logits*optimal[:,:,0]).sum(1) / optimal[:,:,0].sum(1).clamp_min(1)
    loss = .8*dense + direction + task + .45*preference[positive].sum()/positive.sum().clamp_min(1)
    selected = adjacent.masked_fill(~legal[:,:,None],-1.e5).argmax(1)
    correct = gradients.gather(1,selected[:,None])[:,0]
    allowed = (gradients*legal[:,:,None]).any(1)
    decisions = optimal[:,:,0].gather(1,logits.argmax(1)[:,None])[:,0]
    counts = torch.cat([(correct*allowed).sum(0), allowed.sum(0), decisions.sum()[None], positive.sum()[None]])
    return loss, counts


def fit(steps):
    torch.manual_seed(16753)
    torch.set_num_threads(1)
    rng = np.random.default_rng(16753)
    train = np.memmap(FOLDER/"fit.bin",mode="r",dtype=np.uint8).reshape(-1,RECORD)
    check = np.memmap(FOLDER/"check.bin",mode="r",dtype=np.uint8).reshape(-1,RECORD)
    stocks = train[:,WIDTH-26:WIDTH]
    tight = np.flatnonzero(stocks[:,22].astype(np.int16)-stocks[:,10] <= 4)
    costs = train[:,-24:].reshape(-1,8,3)[:,:,0]
    forks = np.flatnonzero((costs < 200).any(1) & (costs == 200).any(1))
    difficult = np.flatnonzero((costs < 255).sum(1) > 2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = RouteFields().to(device)
    opt = torch.optim.AdamW(net.parameters(),lr=.00065,weight_decay=.01)
    probe = rng.choice(len(check), min(4096,len(check)), replace=False)
    history = []
    best = float("-inf")
    for step in range(1,steps+1):
        idx = np.r_[rng.integers(len(train),size=32),rng.choice(tight,20),rng.choice(forks,24),rng.choice(difficult,20)]
        loss,_ = objective(net,np.asarray(train[idx]),int(rng.integers(8)),device)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
        if step in (int(.65*steps),int(.90*steps)):
            for group in opt.param_groups:
                group["lr"] *= .45
        if step%250==0 or step==steps:
            with torch.inference_mode():
                counts = sum(objective(net,np.asarray(check[part]),0,device)[1] for part in np.array_split(probe,64))
            a = counts.cpu().numpy()
            metrics = np.r_[a[:3]/np.maximum(a[3:6],1), a[6]/max(a[7],1)]
            history.append([step,metrics.tolist()])
            print(history[-1],flush=True)
            score = metrics[0]+.5*metrics[1]+metrics[-1]
            if score>best:
                best = score
                torch.save({k:v.detach().cpu() for k,v in net.state_dict().items()},HERE/"route-fields.pt")
    (HERE/"field-fit.json").write_text(json.dumps(dict(history=history,train=len(train),check=len(check),
        metric=["F descent","R descent","B descent","shortest feasible continuation"],
        sha256=sha256((HERE/"route-fields.pt").read_bytes()).hexdigest()),indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--steps",type=int,default=2400)
    fit(p.parse_args().steps)
