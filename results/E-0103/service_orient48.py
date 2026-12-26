"""Восемь перестановок обычной сети. При выводе нет поворотов карты или голосования."""
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from orientation_ties import plane,MAPS
from service_radial47 import state,policy
from policy_impl import batch,encode
from rotation_probe import transformed
from frontier_data import FOLDER
from protocol import read,course

def indices(g):
    idx=np.arange(627)
    sign=np.ones(627,dtype=int)
    idx[:512]=(16*np.arange(32)[:,None]+plane(4,g)).ravel()
    rot=np.eye(2,dtype=int)
    if g>=4:rot[0,0]=-1
    for _ in range(g%4):rot=np.array([[0,-1],[1,0]])@rot
    for j in (544,546):
        idx[j:j+2]=j+np.abs(rot).argmax(axis=0)
        sign[j:j+2]=rot.sum(axis=0)
    idx[552:615]=552+(7*plane(3,g)[:,None]+np.arange(7)).ravel()
    idx[615:623]=615+MAPS[g]
    assert np.array_equal(np.sort(idx),np.arange(627))
    return idx,sign

def orient(root,g):
    weights={k:v.clone() for k,v in root.items()}
    for k in ("layers.0.weight","layers.1.weight","layers.2.weight"):
        weights[k]=root[k].flatten(2)[:,:,plane(3,g)].reshape_as(root[k])
    idx,sign=indices(g)
    w=root["head.0.weight"]
    weights["head.0.weight"]=w[:,idx]*w.new_tensor(sign)[None,:]
    for j in (544,545):
        # x/(w-1) becomes 1-x/(w-1) on an inverted axis; dx/(w-1) only changes sign.
        if sign[j]<0:weights["head.0.bias"]+=w[:,idx[j]]
    for k in ("head.2.weight","head.2.bias"):weights[k]=root[k][MAPS[g]]
    return weights

def permute(weights,perms):
    w=weights.copy()
    for j in range(3):
        prefix=f"layers.{j}."
        k=prefix+"weight"
        w[k]=weights[k][perms[j]]
        if j:w[k]=w[k][:,perms[j-1]]
        w[prefix+"bias"]=weights[prefix+"bias"][perms[j]]
    idx=np.arange(627)
    idx[:512]=(16*perms[2][:,None]+np.arange(16)).ravel()
    idx[512:544]=512+perms[2]
    w["head.0.weight"]=weights["head.0.weight"][perms[3]][:,idx]
    w["head.0.bias"]=weights["head.0.bias"][perms[3]]
    w["head.2.weight"]=weights["head.2.weight"][:,perms[3]]
    return w

def features(w,j,outgoing=True):
    k=f"layers.{j}." if j<3 else "head.0."
    x=[w[k+"weight"].flatten(1),w[k+"bias"][:,None]]
    if outgoing:
        if j<2:x+=[w[f"layers.{j+1}.weight"].transpose(0,1).flatten(1)]
        elif j==2:
            a=w["head.0.weight"]
            x+=[a[:,:512].reshape(128,32,16).transpose(0,1).flatten(1),a[:,512:544].T]
        else:x+=[w["head.2.weight"].T]
    return torch.cat(x,dim=1).double()

def distance(a,b):
    return sum((v.double()-b[k].double()).square().sum().item() for k,v in a.items())

def align(root,other):
    orders=[np.arange(n) for n in (16,24,32,128)]
    for loop in range(25):
        changed=False
        for j in (list(range(4)) if loop%2==0 else [3,2,1,0]):
            prior=orders[j].copy()
            orders[j]=np.arange(len(prior))
            x=features(root,j,loop>0)
            y=features(permute(other,orders),j,loop>0)
            rows,cols=linear_sum_assignment((x@y.T).numpy(),maximize=True)
            assert np.array_equal(rows,np.arange(len(rows)))
            orders[j]=cols
            if not np.array_equal(cols,prior):changed=True
        if not changed and loop>0:break
    return permute(other,orders),orders

def mean(models):
    return {k:torch.stack([w[k]for w in models]).double().mean(0).float()for k in models[0]}

def blend(root,other,part):
    return {k:v+part*(other[k]-v)for k,v in root.items()}

def train_inputs(g):
    bank=read(FOLDER/"train.json")["native"]
    assert all("train" in row["name"]for row in bank)
    def even4(row):return len(row["grid"])%4==0 and len(row["grid"][0])%4==0
    rows=[row for row in bank if even4(row)][:8]+[row for row in bank if not even4(row)][:8]
    before=[]
    after=[]
    eligible=[]
    for row in rows:
        twin=transformed(row,g%4,g>=4)if g else row
        a,b=course.CourseRide(row),course.CourseRide(twin)
        for act in (0,1,2,3,7,5):
            before.append(encode(a.view()))
            after.append(encode(b.view()))
            eligible.append(even4(row))
            u=a.step(act)[1]
            v=b.step(int(MAPS[g,act]))[1]
            assert u==v
            if u:break
    assert len(eligible)>32
    return batch(before,"cpu"),batch(after,"cpu"),torch.tensor(eligible)

@torch.inference_mode()
def validate(source):
    net=policy(source/"weights.pt","cpu")
    root=state(source)
    receipt={}
    for g in range(8):
        new=orient(root,g)
        if g==0:assert all(torch.equal(v,new[k])for k,v in root.items())
        aligned,perms=align(root,new)
        before,after,ok=train_inputs(g)
        net.load_state_dict(root)
        target=net(*after)[:,MAPS[g]]
        net.load_state_dict(new)
        raw=net(*before)
        net.load_state_dict(aligned)
        pred=net(*before)
        err=float((raw[ok]-target[ok]).abs().max())
        perm=float((pred-raw).abs().max())
        assert err<5.e-5 and perm<5.e-5,(g,err,perm)
        original=distance(root,new)
        adjusted=distance(root,aligned)
        assert adjusted<=original+1.e-6
        receipt[g]=dict(samples=len(ok),aligned_bins=int(ok.sum()),exact_bins_error=err,permutation_error=perm,
             uneven_bins_error=float((target[~ok]-raw[~ok]).abs().max()),drift_count=int((raw[~ok].argmax(1)!=target[~ok].argmax(1)).sum()),
             distance2=original,aligned_distance2=adjusted,order=[p.tolist() for p in perms])
    return receipt
