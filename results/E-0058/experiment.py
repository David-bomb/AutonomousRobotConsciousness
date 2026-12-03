import argparse
from collections import Counter,deque
from copy import copy
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT/"results/E-0018"),str(ROOT)]

import numpy as np
import torch
from finish58 import BlindView,Encoder,Model,MOVES,Routes
from maze.environment import Environment,Status
from maze.levels import Level

TRAIN=ROOT/"results/E-0020/train-t01/train.jsonl"
DEV=ROOT/"results/E-0018/data/dev.jsonl"
REF=ROOT/"results/E-0020/itinerary/runs/I02/rl-08.jsonl"
BASE=ROOT/"results/E-0020/itinerary/runs/I02/frozen.pt"
PINS={TRAIN:"ad9d1224b63f5cef2d674e0a52b15f618a8e87be525b3a998e97d79e721ad0c3",
      DEV:"c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537",
      REF:"8f6606c9252f9d82ee74c006b8531cb40f633322f03805868428b218ba7459a9",
      BASE:"2af54dc966afba669530c439c99c49d401a46135a79ec8ceb58b01f6f01df695"}
RUN=HERE/"runs"
MODES=("strict","soft")


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path):
    return [json.loads(s) for s in path.read_text(encoding="utf-8-sig").splitlines()]


def bank(path):
    if path not in (TRAIN,DEV,REF) or sha(path)!=PINS[path]:raise ValueError("unapproved bank")
    return rows(path)


def write(path,r):path.write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding="utf-8")


def append(path,r):
    with path.open("a",encoding="utf-8") as f:f.write(json.dumps(r,ensure_ascii=False)+"\n")


def model():
    if sha(BASE)!=PINS[BASE]:raise ValueError("base weights")
    torch.manual_seed(58002)
    m=Model().eval()
    m.base.load_state_dict(torch.load(BASE,map_location="cpu",weights_only=True))
    return m


def clone_step(e,a):
    n=copy(e);n._memory=copy(e._memory)
    n.step(MOVES[a])
    return n


def solvable(e):
    queue=deque([e]);seen=set()
    while queue:
        p=queue.popleft()
        if p.status is Status.SUCCESS:return True
        if p.status is not Status.RUNNING:continue
        key=(p.steps,p.position,p.fuel,p.health)
        if key in seen:continue
        seen.add(key)
        for a in range(8):queue.append(clone_step(p,a))
    return False


def math_check(out):
    routes=lru_cache(maxsize=256)(Routes)
    counts=Counter()
    def choices(e,plain=False):
        v=BlindView.observe(e.view)
        r=routes(v.memory,e.level.goal,0)
        return {a for a,_,_ in r.eligible(v,plain)},r.known[v.position[1]*r.w+v.position[0]]
    def all_finish(e,depth=0,plain=False):
        if e.status is not Status.RUNNING:return e.status is Status.SUCCESS
        acts,remaining=choices(e,plain)
        if not acts:raise ValueError(("certificate lost",e.view,depth))
        for a in acts:
            nxt=clone_step(e,a)
            if nxt.status is Status.RUNNING:
                next_a,nleft=choices(nxt,plain)
                if not next_a or nleft!=remaining-1:raise ValueError(("lost suffix",e.view,a,nleft,remaining))
            if not all_finish(nxt,depth+1,plain):return False
        return True
    layouts=[["A.B"],["AFRB"],["A.R","F.B"],["FA.B"],["A#B",".F.","R.."],
             ["A.F",".#B","R.F"],["RAF","F.B"],["A..#B"],["AR.FB"]]
    for i,grid in enumerate(layouts):
        local=Counter()
        for fuel in (1,2,4):
            for health in (1,2,4):
                lv=Level.parse("\n".join([f"synthetic-{i}",f"{fuel} {health}",*grid]))
                for limit in (2,4,7):
                    for prefix in ((),(0,),(1,),(1,3),(2,0),(2,1),(3,1)):
                        e=Environment(lv,limit=limit)
                        for a in prefix:
                            if e.status is Status.RUNNING:e.step(MOVES[a])
                        if e.status is not Status.RUNNING:continue
                        acts,_=choices(e);local["roots"]+=1
                        if not acts:continue
                        local["certificates"]+=1;valid=solvable(e)
                        if valid:
                            local["solvable"]+=1
                            if not all_finish(e):raise ValueError(("solvable lost",grid,fuel,health,limit,prefix))
                            if choices(e,True)[0] and not all_finish(e,plain=True):raise ValueError("plain lost")
                        else:local["impossible"]+=1
                        local["odd" if e.steps%2 else "even"]+=1
        append(out/"fixtures.jsonl",dict(grid=grid,counts=local));counts.update(local)
    if min(counts[k] for k in ("solvable","impossible","even","odd"))<=0:raise ValueError(counts)
    for symbol,n,expected in [("F",100,"SUCCESS"),("F",101,"EMPTY"),("R",199,"SUCCESS"),("R",200,"BROKEN")]:
        cells=["."]*(n+2);cells[0]="A";cells[1]=symbol;cells[-1]="B"
        if symbol=="R":
            cells[51]="F";cells[146]="F"
        e=Environment(Level.parse("capacity\n100 100\n"+"".join(cells)))
        while e.status is Status.RUNNING:e.step(MOVES[1])
        assert e.status.name==expected,(symbol,n,e.status)
        append(out/"fixtures.jsonl",dict(symbol=symbol,delay=n,status=e.status.name))
    for symbol,expected in [("F","BROKEN"),("R","EMPTY"),("B","SUCCESS")]:
        e=Environment(Level.parse("last-tick\n2 1\n"+("A"+symbol+("." if symbol=="B" else "B"))))
        e.step(MOVES[0]);e.step(MOVES[1]);assert e.status.name==expected
    for name,grid,path,required in [
            ("marginals",[".F.R.","A###B",".R.F."],[0,1,1,1,3,3,3,2,2,1,1,1,3,3,3,0],set()),
            ("ties",[".A.",".#.",".B."],[3,2,2,0,0,1,1,2,2,0,0,3],{1,3})]:
        e=Environment(Level.parse("\n".join([name,"100 100",*grid])))
        for a in path:e.step(MOVES[a])
        assert e.position==e.level.start
        available,_=choices(e)
        assert available==required,(name,available,e.view)
        append(out/"fixtures.jsonl",dict(case=name,eligible=sorted(available),memory=e.view.memory))
    e=Environment(Level.parse("standing\n5 5\nAF.B"));e.step(MOVES[1])
    v=BlindView.observe(e.view);options=routes(v.memory,e.level.goal,0)
    assert options.limits(1,(0,None),v.moved)[0]==100
    e.step(MOVES[0]);v=BlindView.observe(e.view)
    assert options.limits(1,(0,None),v.moved)[0]==1
    write(out/"result.json",counts)


def episode(m,r,mode,rng=None):
    scene=Environment(Level.parse("\n".join([r["name"],f'{r["fuel"]} {r["health"]}',*r["grid"]])))
    enc=Encoder(m,mode);device=next(m.head.parameters()).device
    moves=[];items=[];certs=0;changes=0;proposed=0;first=None
    while scene.status is Status.RUNNING:
        features,prior,mask,base,n,suggestion=enc.encode(BlindView.observe(scene.view))
        proposed+=suggestion!=base
        if n:
            certs+=1
            if first is None:first=scene.steps
        if mask.sum()==1:a=int(mask.argmax())
        else:
            args=[torch.as_tensor(z,device=device) for z in (features,prior,mask)]
            with torch.no_grad():logits=m(*args)
            if rng is None:a=int(logits.argmax())
            else:
                probs=(logits/.8).softmax(-1).cpu().numpy().astype(float)
                a=int(rng.choice(8,p=probs/probs.sum()));items.append((features,prior,mask,a))
        changes+=a!=base;moves.append(str(a));scene.step(MOVES[a])
    return dict(name=r["name"],family=r["family"],success=int(scene.status is Status.SUCCESS),
                status=scene.status.name,steps=scene.steps,moves="".join(moves),
                refuels=scene.refuels,repairs=scene.repairs,certificates=certs,first=first,changes=changes,proposed=proposed,
                reward=float(scene.status is Status.SUCCESS)-.001*min(scene.steps,150)),items


def evaluate(m,mode,out,tag):
    ref={r["name"]:r for r in bank(REF)};data=[]
    for level in bank(DEV):
        row,_=episode(m,level,mode);data.append(row);append(out/f"{tag}.jsonl",row)
        orig=ref[row["name"]]
        if mode=="off" and any(row[k]!=orig[k] for k in ("status","moves","steps","refuels","repairs")):
            raise ValueError(("baseline discrepancy",row["name"]))
        if mode in ("strict","plain") and orig["success"] and not row["success"]:
            raise ValueError(("strict failure",row["name"]))
    wins=[r for r in data if r["success"]]
    result=dict(tag=tag,mode=mode,score=len(wins),steps=sum(r["steps"] for r in wins),
                covered=sum(r["certificates"]>0 for r in data),changed=sum(r["changes"]>0 for r in data),
                proposals=sum(r["proposed"]>0 for r in data),
                families=Counter(r["family"] for r in wins),stops=Counter(r["status"] for r in data),
                gained=[r["name"] for r in wins if not ref[r["name"]]["success"]],
                lost=[r["name"] for r in data if not r["success"] and ref[r["name"]]["success"]])
    append(out/"scores.jsonl",result)
    return result


def train(m,mode,out,pilot):
    fixed=model();m.head.cuda()
    opt=torch.optim.Adam(m.head.parameters(),lr=.003)
    map_rng=np.random.default_rng(58002);action_rng=np.random.default_rng(58003)
    start=1;maps=bank(TRAIN)
    if not pilot:
        state=torch.load(RUN/("T02p-"+mode)/"resume.pt",weights_only=True,map_location="cpu")
        m.load_state_dict(state["model"]);opt.load_state_dict(state["opt"])
        map_rng.bit_generator.state=state["maps"];action_rng.bit_generator.state=state["actions"];start=state["u"]+1
    for u in range(start,6 if pilot else 33):
        before=[v.detach().clone() for v in m.head.parameters()]
        checks=[];delta=[];opt.zero_grad()
        for index in map_rng.choice(len(maps),size=12,replace=False):
            r=maps[index];b,_=episode(fixed,r,mode);s,items=episode(m,r,mode,action_rng)
            adv=s["reward"]-b["reward"];delta.append(adv)
            append(out/"episodes.jsonl",dict(update=u,baseline=b,sampled=s,advantage=adv))
            if not items:continue
            values,priors,masks,actions=zip(*items)
            z=[torch.as_tensor(np.stack(v),device="cuda") for v in (values,priors,masks)]
            logits=m(*z)/.8;idx=torch.tensor(actions,device="cuda")[:,None]
            (-adv*logits.log_softmax(-1).gather(1,idx).sum()/12).backward()
            checks.append(([a[:16] for a in z],logits[:16].detach().softmax(-1)))
        grad=float(torch.nn.utils.clip_grad_norm_(m.head.parameters(),1.));opt.step()
        with torch.no_grad():
            dw=max(float((v-p).abs().max()) for v,p in zip(m.head.parameters(),before))
            dp=max((float(((m(*z)/.8).softmax(-1)-old).abs().max()) for z,old in checks),default=0.)
        append(out/"updates.jsonl",dict(update=u,gradient=grad,weights=dw,physical_probabilities=dp,advantages=delta,
                                      gpu=torch.cuda.get_device_name(),device=str(next(m.head.parameters()).device),peak=torch.cuda.max_memory_reserved()))
        if u in (8,16,32):torch.save(m.state_dict(),out/f"rl-{u:02}.pt")
        if pilot and dw>0 and dp>0:break
        if pilot and u==5:
            write(out/"closed.json",dict(reason="no RL shift after five preregistered batches",mode=mode))
            return
    torch.save(dict(model=m.state_dict(),opt=opt.state_dict(),maps=map_rng.bit_generator.state,
                    actions=action_rng.bit_generator.state,u=u),out/"resume.pt")


def main():
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("T-MATH","T00","T00b","T01","T02p","T02t","T03"))
    p.add_argument("--mode",choices=MODES)
    args=p.parse_args();stage=args.stage;mode=args.mode
    if (stage in ("T02p","T02t"))!=(mode is not None):p.error("--mode is required only for training")
    out=RUN/(stage+("-"+mode if mode else ""));out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1);torch.manual_seed(58002)
    write(out/"inputs.json",dict(files={p.name:s for p,s in PINS.items()},code={p.name:sha(p) for p in HERE.glob("*.py")}))
    if stage=="T-MATH":math_check(out);return
    m=model()
    if stage in ("T00","T00b"):evaluate(m,"off",out,"baseline")
    if stage=="T01":
        for variant in ("strict","plain","soft"):evaluate(m,variant,out,variant)
    if stage in ("T02p","T02t"):
        m.variant.fill_(MODES.index(mode));train(m,mode,out,stage=="T02p")
    if stage=="T03":
        best=None
        for i,variant in enumerate(MODES):
            if (RUN/("T02p-"+variant)/"closed.json").exists():continue
            for u in (8,16,32):
                path=RUN/("T02t-"+variant)/f"rl-{u:02}.pt"
                m.load_state_dict(torch.load(path,weights_only=True,map_location="cpu"))
                s=evaluate(m,variant,out,f"{variant}-{u:02}")
                rank=(s["score"],-s["steps"],-i,-u)
                if best is None or rank>best:
                    best=rank;(out/"frozen.pt").write_bytes(path.read_bytes())
                    write(out/"selection.json",dict(mode=variant,update=u,score=s["score"],sha=sha(path)))


if __name__=="__main__":main()
