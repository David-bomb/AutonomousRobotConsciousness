"""Nine independent native trajectories per dev geometry, plus freeze of the registered winner."""
from collections import Counter
import multiprocessing as mp
import time
from data81 import *
from actor81 import BlindView,Encoder,MOVES,Policy,unpack
from compare81 import variants
from scale81 import logits

REF=A72/"runs/A02-A/rl-024.jsonl"
REF_SHA="db50ed1ba9e8d5ac63adc59560e063181f87112b4fc588b6e52f861b126fa335"

def one(job):
    row,ref,cs,best=job
    enc=Encoder();head,c=unpack(RUN/"M03t/final.pt")
    before,initial_c=unpack(RUN/"M03t/initial.pt")
    assert initial_c==c==cs[best]
    result={}
    for tag in [*cs,"RL"]:
        e=environment(row);moves=[];guard=[];op=[];tie_rows=[];scale=c if tag=="RL" else cs[tag]
        added=head if tag=="RL" else None
        policy=Policy(scale,added,enc)
        while e.status is Status.RUNNING:
            v=BlindView.observe(e.view);x,d,g,ids=enc.encode(v);b=logits(d,g,ids,scale)
            with torch.no_grad():z=b if added is None else added(torch.from_numpy(x),torch.from_numpy(b)).numpy()
            a=int(z.argmax())
            # The deployed Policy and evaluator use identical arithmetic. Exercise the entry point here.
            if MOVES.index(policy(v))!=a:raise ValueError("Entry-point mismatch")
            if tag==best:
                with torch.no_grad():z0=before(torch.from_numpy(x),torch.from_numpy(b)).numpy()
                if not np.array_equal(z,z0):raise ValueError("Nonzero initial RL correction")
            if tag=="C1":
                _,idx,p=enc.advisors.distribution(v)
                if int(idx[p.argmax()])!=a:raise ValueError("Native A72 differs from C1")
            if tag=="C0" and a!=g:raise ValueError("Zero does not recover guard")
            tied=np.flatnonzero(z==z.max())
            if len(tied)>1:tie_rows.append([e.steps,tied.tolist(),a])
            op.append(str(int(len(ids)>1)));moves.append(a);guard.append(g);e.step(MOVES[a])
        out=dict(name=row["name"],family=row["family"],scale=scale,**outcome(e,moves),guard_moves="".join(map(str,guard)),
            opportunities="".join(op),choices=op.count("1"),switches=sum(a!=b for a,b in zip(moves,guard)),ties=tie_rows)
        if tag=="C1":
            for k in ("name","family","steps","moves","status","success","refuels","repairs"):
                if out[k]!=ref[k]:raise ValueError(f"{row['name']} {k}: historical A72 mismatch")
        result[tag]=out
    return result

def pair(left,right):
    assert [r["name"] for r in left]==[r["name"] for r in right]
    return dict(gained=[a["name"] for a,b in zip(left,right) if a["success"]>b["success"]],
                lost=[a["name"] for a,b in zip(left,right) if a["success"]<b["success"]],
                changed=sum(a["moves"]!=b["moves"] for a,b in zip(left,right)))
def main():
    out=begin("M04");start=time.perf_counter();setup();cs=variants()
    chosen=read(RUN/"M02/result.json")["winner"];rr=bank("dev")
    if sha(REF)!=REF_SHA:raise ValueError("A72 reference archive changed")
    refs={v["name"]:v for v in lines(REF)}
    assert len(refs)==100 and set(refs)=={r["name"] for r in rr}
    tags=[*cs,"RL"];all_rows={k:[] for k in tags}
    with mp.get_context("spawn").Pool(2,initializer=setup) as pool:
        for i,rec in enumerate(pool.imap(one,[(r,refs[r["name"]],cs,chosen) for r in rr])):
            for tag in tags:
                row=rec[tag];record(out/(tag+".jsonl"),row);all_rows[tag].append(row)
            if (i+1)%10==0:write(out/"progress.json",dict(maps=i+1))
    summary={}
    for tag,group in all_rows.items():
        summary[tag]=dict(success=sum(r["success"] for r in group),win_steps=sum(r["steps"] for r in group if r["success"]),
            steps=sum(r["steps"] for r in group),opportunities=sum(r["choices"] for r in group),switches=sum(r["switches"] for r in group),
            ties=sum(len(r["ties"]) for r in group),terminal=dict(Counter(r["status"] for r in group)),
            families={f:sum(r["success"] for r in group if r["family"]==f) for f in sorted({r["family"] for r in group})})
    best=max((chosen,"RL"),key=lambda k:(summary[k]["success"],-summary[k]["win_steps"]))
    source=RUN/"M03t"/("final.pt" if best=="RL" else "initial.pt")
    (out/"selected.pt").write_bytes(source.read_bytes())
    contrasts={k:pair(v,all_rows["C1"]) for k,v in all_rows.items()}
    contrasts["RL_minus_own_start"]=pair(all_rows["RL"],all_rows[chosen])
    for suffix in ("05","15","30"):contrasts["P_minus_N_"+suffix]=pair(all_rows["P"+suffix],all_rows["N"+suffix])
    write(out/"pairs.json",contrasts)
    write(out/"result.json",dict(frozen=best,positive=chosen,scale=cs[chosen],sha=sha(source),variants=summary,
            C1_historical_exact=100,seconds=time.perf_counter()-start))
    print("M04",best,{k:v["success"] for k,v in summary.items()},flush=True)
if __name__=="__main__":main()
