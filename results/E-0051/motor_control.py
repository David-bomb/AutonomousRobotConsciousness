"""Registered PP06 intervention. Preserve E44's exact physical choice whenever the selected address agrees."""
from collections import Counter
from functools import lru_cache
import numpy as np
from run import (D,OUT,torch,init,mp,bank,cached,read,readlines,save,append,outcome,e44,MOVES,
                 Environment,Status,BlindView,Policy)
def ride(job):
    case,weight=job;net=cached(weight)
    controller=Policy(net);original=e44.Policy(net.e44)
    @lru_cache(maxsize=256)
    def decide(v):
        pp=controller.prepare(v)
        with torch.inference_mode():
            route,action=net.scores(torch.from_numpy(pp.z))
            i=int(route.argmax());a=int(action[i].argmax())
        address=int(pp.sites[pp.plans[i,0]])
        retained=address==pp.original
        actual=MOVES.index(original(v)) if retained else a
        order=tuple(int(pp.sites[t]) for t in pp.plans[i] if t>=0)
        return actual,a,retained,order,pp.original
    e=Environment(case[2]);moves=[];branches=[];native_moves=[];orders=[];counts=Counter()
    while e.status is Status.RUNNING:
        a,raw,keep,order,base_address=decide(BlindView.observe(e.view))
        moves.append(a);native_moves.append(raw);branches.append("0" if keep else "1")
        key=(order,base_address)
        if orders and orders[-1][0]==key:orders[-1][1]+=1
        else:orders.append([key,1])
        counts["matched_address"]+=int(keep);counts["replaced_command"]+=int(keep and raw!=a)
        e.step(MOVES[a])
    return dict(**outcome(case,e,moves),orders=orders,address_changed="".join(branches),
                untreated_actions="".join(map(str,native_moves)),counts=dict(counts))


def main():
    init()
    assert (OUT/"PP04-complete.json").is_file()
    assert (D/"evaluation"/"motor-review.md").is_file()
    controls={r["name"]:r for r in readlines(OUT/"PP00-reference-dev.jsonl")}
    primary={r["name"]:r for r in readlines(OUT/(read("PP03-selected.json")["tag"]+"-dev.jsonl"))}
    with mp.get_context("spawn").Pool(4,initializer=init) as pool:
        for phase,weight in (("before","before.pt"),("supervised","supervised.pt"),("rl","frozen.pt")):
            tag="PP06-"+phase
            assert not (OUT/(tag+"-started.json")).exists()
            import time,traceback
            save(tag+"-started.json",dict(time=time.time()))
            try:
                root=cached("before.pt").e44.state_dict();current=cached(weight).e44.state_dict()
                assert root.keys()==current.keys() and all(torch.equal(root[k],current[k]) for k in root)
                joint_tag={"before":"PP00-before","supervised":read("PP02-selected.json")["tag"],
                           "rl":read("PP03-selected.json")["tag"]}[phase]
                matched_joint={v["name"]:v for v in readlines(OUT/(joint_tag+"-dev.jsonl"))}
                rows=[];divergences=[]
                for row in pool.imap(ride,[(c,weight) for c in bank("dev").values()]):
                    append(tag+"-dev.jsonl",row);rows.append(row)
                    other=controls[row["name"]];a=row["moves"];b=other["moves"]
                    if a!=b:
                        ix=next((i for i,(l,r) in enumerate(zip(a,b)) if l!=r),None)
                        assert ix is not None,("Unequal terminal length after identical command prefix",row["name"])
                        assert row["address_changed"][ix]=="1"
                        divergences.append(dict(name=row["name"],step=ix,old=b[ix],new=a[ix]))
                def compare(ref):
                    return dict(gains=[r["name"] for r in rows if r["success"]>ref[r["name"]]["success"]],
                                losses=[r["name"] for r in rows if r["success"]<ref[r["name"]]["success"]])
                assert len(rows)==len(controls)==100 and {r["name"] for r in rows}==controls.keys()
                report=dict(score=sum(r["success"] for r in rows),n=len(rows),same_weight_joint=joint_tag,
                            compared_same_weight=compare(matched_joint),frozen_e44_tensors=len(root),
                            status=dict(Counter(r["status"] for r in rows)),
                            compared_E44=compare(controls),compared_primary_RL=compare(primary),
                            steps=sum(r["steps"] for r in rows),
                            matched_address=sum(r["counts"]["matched_address"] for r in rows),
                            replaced_command=sum(r["counts"]["replaced_command"] for r in rows),
                            first_divergence=divergences)
                save(tag+"-score.json",report);print(tag,report["score"],flush=True)
            except Exception:
                save(tag+"-failed.json",dict(time=time.time(),traceback=traceback.format_exc()));raise
            save(tag+"-complete.json",dict(time=time.time()))
if __name__=="__main__":main()
