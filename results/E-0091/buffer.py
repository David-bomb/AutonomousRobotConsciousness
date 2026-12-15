import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import os
for variable in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[variable]="1"
from pathlib import Path
import numpy as np
import torch

from experiment import BASE,ROLES,RUN,TAPES,bank,begin,env,fields,get,hashed,lines,log,open_input,save,sha
from policy_impl import BlindView,MOVES,Public,legal_moves,projected_pair

def lock():
    out=begin("EX-LOCK")
    db=bank(out,"train")
    roster=get(open_input(out,ROLES))["rl"]
    groups={f:sorted((n for n in roster if db[n]["family"]==f),key=lambda n:hashed("91001/"+n))
            for f in sorted({db[n]["family"] for n in roster})}
    fit=sorted(n for grp in groups.values() for n in grp[:64])
    diag=sorted(n for grp in groups.values() for n in grp[64:])
    geom=set()
    for n in roster:
        grid=np.array([list(r) for r in db[n]["grid"]])!="#"
        y,x=np.nonzero(grid)
        grid=grid[y.min():y.max()+1,x.min():x.max()+1]
        geom.add(min((g.shape,g.tobytes()) for k in range(4) for rot in [np.rot90(grid,k)] for g in (rot,rot[:,::-1])))
    assert len(geom)==len(set(roster))==800 and len(fit)==640 and len(diag)==160 and not set(fit)&set(diag)
    window=(".#.","...","...")
    assert 4 not in legal_moves(window) and 7 not in legal_moves(window) and 5 in legal_moves(window)
    assert projected_pair(1,1,[1,5])==(1,1,False) and projected_pair(4,5,[1,5])==(5,5,True)
    from fit import expectile,backup
    r=torch.tensor([-2.,2.])
    assert torch.allclose(expectile(r),torch.tensor([1.2,2.8]))
    assert torch.allclose(backup(torch.tensor([.999,-.001]),torch.tensor([True,False]),torch.tensor([100.,1.])),torch.tensor([.999,.989]))
    v=BlindView(("??",),window,(0,0),1,0,None,0,None,None)
    assert (fields(v),1,2,3)!=(fields(v),1,3,3) and fields(v)==fields(v)
    save(out/"split.json",dict(fit=fit,diagnostic=diag))
    for path in TAPES:open_input(out,path)
    save(out/"checks.json",dict(geometries=len(geom),fit=len(fit),diagnostic=len(diag),paired_sources=4,mask=True,expectile=True,terminal=True))

def init_world():
    global PUBLIC
    torch.set_num_threads(1)
    PUBLIC=Public()

def cross(bits):
    a,b=bits
    return bool(a and b and ((a|b).bit_count()>1))

def decode(job):
    out,g,role,tapes=job
    name=g["name"]
    states={};keys=[];features=[];physical=[];buckets=[];anchors=[]
    public_bits=[];hidden={};sample=[];action_rows=[];fallback=0
    for row in tapes:
        ident=row["id"]
        batch,slot,arm,member=ident.split("-")
        src=2*int(arm=="own")+int(member)
        e=env(out,g,"archive",id=ident,role=role)
        assert row["name"]==name and row["family"]==g["family"]
        idx=[];labels=[]
        for t,ch in enumerate(row["moves"]):
            v=BlindView.observe(e.view)
            sid=states.get(v)
            if sid is None:
                sid=len(keys);states[v]=sid
                x,p,bucket,anchor,exception=PUBLIC.encode(v)
                keys.append(fields(v));features.append(x);physical.append(p);buckets.append(bucket);anchors.append(anchor)
                public_bits.append([0,0]);fallback+=int(exception)
            idx.append(sid);action=int(ch);p=physical[sid]
            if action not in p:raise ValueError((name,ident,t,p,action))
            j=int(p[0]!=action);labels.append(j)
            public_bits[sid][j]|=1<<src
            if p[0]!=p[1]:
                full=(sid,t,e.fuel,e.health)
                if full not in hidden:hidden[full]=([0,0],[[],[]],ident)
                bits,values,representative=hidden[full]
                bits[j]|=1<<src
                length=row["steps"]-t
                disc=.99**length
                values[j].append(row["success"]*.99**(length-1)-.1*(1-disc))
                if ident<representative:hidden[full]=(bits,values,ident)
            e.step(MOVES[action])
        assert (e.steps,e.status.name,e.refuels,e.repairs,int(e.status.name=="SUCCESS"))==tuple(row[k] for k in ("steps","status","refuels","repairs","success"))
        for t,(sid,j) in enumerate(zip(idx,labels)):
            last=t+1==len(idx)
            action_rows.append((sid,sid if last else idx[t+1],j,int(last),int(last and row["success"])))
        sample.append(dict(id=ident,steps=e.steps,status=e.status.name,refuels=e.refuels,repairs=e.repairs))
    counts=np.zeros((32,2),dtype=np.int32)
    for sid,bits in enumerate(public_bits):
        if physical[sid][0]!=physical[sid][1]:
            counts[buckets[sid]]+=np.asarray(bits)>0
    pubs=sum(map(cross,public_bits))
    matched=[key for key,entry in hidden.items() if cross(entry[0])]
    witness=None
    if matched and role=="diagnostic":
        sid,t,fuel,health=min(matched,key=lambda k:(keys[k[0]],k[1],k[2],k[3],hidden[k][2]))
        bits,values,ident=hidden[sid,t,fuel,health]
        source=next(r for r in tapes if r["id"]==ident)
        witness=dict(name=name,family=g["family"],view_sha=keys[sid],step=t,fuel=fuel,health=health,
                     prefix=source["moves"][:t],id=ident,physical=physical[sid],sources=bits,
                     archive_mean=[sum(z)/len(z) for z in values],archive_counts=list(map(len,values)))
    dest=out/"maps"/(name+".npz")
    np.savez_compressed(dest,x=np.stack(features),pair=np.asarray(physical,np.int8),bucket=np.asarray(buckets,np.int8),
                        anchor=np.asarray(anchors,np.int8),transitions=np.asarray(action_rows,np.int32))
    return dict(name=name,role=role,transitions=len(action_rows),states=len(states),public_two=pubs,full_two=len(matched),
                public_raw=sum(bool(a and b) for a,b in public_bits),fallback=fallback,count=counts.tolist(),
                episodes=sample,witness=witness,sha256=sha(dest))

def build():
    out=begin("EX-BUF");(out/"maps").mkdir()
    split=get(open_input(out,RUN/"EX-LOCK/split.json"));db=bank(out,"train")
    allowed=set(split["fit"]+split["diagnostic"])
    roster=get(open_input(out,ROLES))["rl"]
    records={}
    for path in TAPES:
        for r in lines(open_input(out,path)):
            assert r["id"] not in records
            records[r["id"]]=r
    grouped=defaultdict(list)
    for u in range(1,193):
        names=np.random.default_rng(np.random.SeedSequence([79002,u])).choice(roster,8,replace=False)
        for i,n in enumerate(names):
            for arm in ("joint","own"):
                for member in range(2):
                    r=records.pop(f"{u:03}-{i}-{arm}-{member}")
                    assert r["name"]==n and n in allowed and member==r["member"]
                    grouped[str(n)].append(r)
    assert not records
    counts=np.zeros((32,2),np.int64);maps=counts.copy()
    totals={role:Counter() for role in split}
    fit=set(split["fit"])
    args=[(out,db[n],"fit" if n in fit else "diagnostic",grouped[n]) for n in sorted(grouped)]
    with ProcessPoolExecutor(max_workers=2,initializer=init_world) as pool:
        for i,r in enumerate(pool.map(decode,args)):
            role=r["role"];counts_map=np.array(r["count"])
            if role=="fit":
                counts+=counts_map;maps+=(counts_map>0)
            if r["witness"]:log(out/"witnesses.jsonl",r["witness"])
            tot=totals[role];tot.update({k:r[k] for k in ("transitions","states","public_two","full_two","fallback","public_raw")})
            tot["maps"]+=1;tot["full_two_maps"]+=r["full_two"]>0;tot["public_two_maps"]+=r["public_two"]>0
            log(out/"decoded.jsonl",r)
            if (i+1)%50==0:print("decoded",i+1,flush=True)
    ok=totals["fit"]["transitions"]>=100000 and totals["fit"]["full_two"]>=32 and totals["fit"]["full_two_maps"]>=16
    support=(counts>=16)&(maps>=4)
    save(out/"summary.json",dict(totals=totals,support=support.tolist(),counts=counts.tolist(),maps=maps.tolist(),admitted=ok))
    if not ok:raise RuntimeError("Insufficient offline action overlap")

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("phase",choices=["lock","build"])
    {"lock":lock,"build":build}[p.parse_args().phase]()
