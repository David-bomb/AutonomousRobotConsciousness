import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from policy54 import BlindView,Encoder,Model,MOVES,NAMES,ROOT,Visible,certify,successors
from maze.environment import Environment,Status
from maze.levels import Level

HERE=Path(__file__).resolve().parent
RUN=HERE/"runs"
TRAIN=ROOT/"results/E-0020/train-t01/train.jsonl"
DEV=ROOT/"results/E-0018/data/dev.jsonl"
BASE=ROOT/"results/E-0021/conditional/runs/dagger-frozen.pt"
REF=ROOT/"results/E-0021/conditional/runs/G05-u12-dev.jsonl"
PINS={TRAIN:"ad9d1224b63f5cef2d674e0a52b15f618a8e87be525b3a998e97d79e721ad0c3",
      DEV:"c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537",
      BASE:"a48044255ad37f80dc8f14ab406f363513eff776e07473f276849afd06b1c980",
      REF:"ef9d3d3046a3ebc2628180e794311c6ddeb2aa00da92d6ecdb1599418c0b5e44"}


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return [json.loads(v) for v in path.read_text(encoding="utf-8-sig").splitlines()]


def write(path,r):
    path.write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding="utf-8")


def append(path,r):
    with path.open("a",encoding="utf-8") as f:f.write(json.dumps(r,ensure_ascii=False)+"\n")


def bank(path):
    if path not in (TRAIN,DEV,REF) or sha(path)!=PINS[path]:raise ValueError("unapproved input")
    return read(path)


def env(row):
    return Environment(Level.parse("\n".join([row["name"],f'{row["fuel"]} {row["health"]}',*row["grid"]])))


def initial():
    if sha(BASE)!=PINS[BASE]:raise ValueError("wrong baseline weights")
    net=Model().eval();net.guard.load_state_dict(torch.load(BASE,weights_only=True,map_location="cpu"))
    return net


def census(out):
    records={r["name"]:r for r in bank(REF)};rows=[]
    for r in bank(DEV):
        baseline=records[r["name"]];scene=env(r);seen={};first=None
        for label in baseline["moves"]:
            v=BlindView.observe(scene.view)
            if first is None and v in seen:
                first=dict(start=seen[v],repeat=scene.steps,period=scene.steps-seen[v])
            seen.setdefault(v,scene.steps)
            scene.step(MOVES[int(label)])
        if scene.status.name!=baseline["status"] or scene.steps!=baseline["steps"]:raise ValueError(r["name"])
        if first and scene.status is Status.SUCCESS:raise ValueError("nongenerative repeated successful state")
        rec=dict(name=r["name"],family=r["family"],status=scene.status.name,steps=scene.steps,first=first)
        append(out/"episodes.jsonl",rec);rows.append(rec)
    repeated=[r for r in rows if r["first"]]
    write(out/"result.json",dict(maps=len(rows),baseline_success=sum(r["status"]=="SUCCESS" for r in rows),
          repeated=len(repeated),periods=Counter(r["first"]["period"] for r in repeated),
          stops=Counter(r["status"] for r in repeated),families=Counter(r["family"] for r in repeated)))


def math_check(out):
    # Native fixture with a fully revealed three-cell horizontal strip and a disconnected B.
    level=Level.parse("closed\n8 8\nA..#B")
    scene=Environment(level);scene.step(MOVES[1])
    root=BlindView.observe(scene.view);vis=Visible(root.memory)
    bounce=lambda v: 3 if v.position==(1,0) else 1
    c,why,n=certify(root,vis,bounce)
    if not c:raise ValueError((why,n))
    if certify(root,vis,bounce,budget=1)[:2]!=(False,"budget"):raise ValueError("budget")
    for a in range(8):
        scene.reset();scene.step(MOVES[1]);before=BlindView.observe(scene.view)
        reason,possible=successors(before,before,a,vis)
        scene.step(MOVES[a]);after=BlindView.observe(scene.view)
        if reason=="inside" and after not in possible:raise ValueError((a,reason))
    saved=dict(closed=n)
    fixtures=[("reveal",["A....B"],0,1,"reveal"),("goal",["AB"],0,1,"goal"),
              ("station",["AFR.B"],1,3,"inside"),("two_fuels",["F.A.FB"],0,1,"inside"),
              ("corner",["A#.",".#B","..."],0,5,"inside")]
    for name,grid,steps,a,expected in fixtures:
        e=Environment(Level.parse("\n".join([name,"20 20",*grid])))
        for _ in range(steps):e.step(MOVES[1])
        before=BlindView.observe(e.view);v=Visible(before.memory);reason,possible=successors(before,before,a,v)
        e.step(MOVES[a]);after=BlindView.observe(e.view)
        if reason!=expected or (reason=="inside" and after not in possible):raise ValueError((name,reason,expected))
        saved[name]=dict(reason=reason,branches=len(possible),physical_position=after.position,readings=[after.fuel_distance,after.repair_distance])
    for label,grid,expect in [
            ("switch",["FA.F","#.BR"],"goal"),
            ("cyclic_and_revealing",["FA.F..B"],"reveal"),
            ("two_plateaus",["FA.F","R..R","##B#"],None)]:
        e=Environment(Level.parse("\n".join([label,"20 20",*grid])))
        root=BlindView.observe(e.view);v=Visible(root.memory)
        reason,children=successors(root,root,1,v)
        e.step(MOVES[1]);next_view=BlindView.observe(e.view)
        assert reason=="inside" and next_view in children and root.fuel_distance==next_view.fuel_distance==1
        if expect is None:
            assert root.repair_distance==next_view.repair_distance==1
        else:
            def alternate(obs):
                if obs.position==root.position:return 1
                if label=="switch":return 2 if obs.fuel_distance==1 else 3
                return 3 if obs.fuel_distance==1 else 1
            result=certify(root,v,alternate)
            assert not result[0] and result[1]==expect,(label,result)
        saved[label]=dict(branches=len(children),actual=[next_view.fuel_distance,next_view.repair_distance],escape=expect)
    write(out/"result.json",saved)


def verify_suffixes(row,moves,certificates):
    scene=env(row);states=[]
    for digit in moves:
        states.append(BlindView.observe(scene.view));scene.step(MOVES[int(digit)])
    states.append(BlindView.observe(scene.view))
    if scene.status is Status.SUCCESS:raise ValueError("certificate on a finishing path")
    cache={};checks=0
    for t,_ in certificates:
        root=states[t]
        if root not in cache:cache[root]=(Visible(root.memory),set())
        visible,known=cache[root]
        for i in range(t,len(moves)):
            edge=(states[i],int(moves[i]),states[i+1])
            if edge in known:continue
            v,a,nxt=edge
            why,children=successors(root,v,a,visible)
            if v.memory!=root.memory or why!="inside" or nxt not in children:
                raise ValueError(("physical successor omitted",row["name"],t,i,why))
            known.add(edge);checks+=1
    return checks


def episode(row,net,mode,rng=None):
    scene=env(row);enc=Encoder(net,mode);device=next(net.select.parameters()).device
    actions=[];items=[];certs=[];causes=Counter();changed=0
    while scene.status is Status.RUNNING:
        ctx,prior,mask,base,why,n=enc.encode(BlindView.observe(scene.view));causes[why]+=1
        a=base
        if why=="closed":
            certs.append((scene.steps,n))
            if mode!="off":
                args=[torch.as_tensor(z,device=device) for z in (ctx,prior,mask)]
                with torch.no_grad():logits=net(*args)
                if rng is None:a=int(logits.argmax())
                else:
                    prob=(logits/.7).softmax(-1).cpu().numpy().astype(float)
                    a=int(rng.choice(8,p=prob/prob.sum()))
                    if mask.sum()>1:items.append((ctx,prior,mask,a))
        actions.append(str(a));changed+=a!=base;scene.step(MOVES[a])
    rec=dict(name=row["name"],family=row["family"],status=scene.status.name,success=int(scene.status is Status.SUCCESS),
             moves="".join(actions),steps=scene.steps,refuels=scene.refuels,repairs=scene.repairs,changed=changed,
             certified=len(certs),first_certificate=certs[0] if certs else None,causes=causes,
             reward=int(scene.status is Status.SUCCESS)-.001*min(scene.steps,150))
    if mode=="off" and certs:
        rec["independent_suffix_edges"]=verify_suffixes(row,actions,certs)
    return rec,items


def evaluate(net,mode,out,tag):
    refs={r["name"]:r for r in bank(REF)};rows=[]
    for row in bank(DEV):
        r,_=episode(row,net,mode);append(out/f"{tag}.jsonl",r);rows.append(r)
        ref=refs[r["name"]]
        if mode=="off" or ref["success"]:
            if any(r[k]!=ref[k] for k in ("moves","steps","status","refuels","repairs")):
                raise ValueError(("protected baseline path changed",row["name"]))
        if ref["success"] and r["certified"]:raise ValueError(("false certificate",row["name"]))
    wins=[r for r in rows if r["success"]]
    result=dict(tag=tag,score=len(wins),steps=sum(r["steps"] for r in wins),families=Counter(r["family"] for r in wins),
                stops=Counter(r["status"] for r in rows),changed=sum(r["changed"] for r in rows),
                maps_certified=sum(r["certified"]>0 for r in rows),
                gained=[r["name"] for r in wins if not refs[r["name"]]["success"]],
                lost=[r["name"] for r in rows if not r["success"] and refs[r["name"]]["success"]])
    if tag.startswith("rl-"):
        warm=json.loads((RUN/"C01/selection.json").read_text(encoding="utf-8"))["mode"]
        warm_wins={r["name"] for r in read(RUN/"C01"/f"{warm}.jsonl") if r["success"]}
        current={r["name"] for r in wins}
        result.update(gained_from_c01=sorted(current-warm_wins),lost_from_c01=sorted(warm_wins-current))
    append(out/"scores.jsonl",result)
    return result


def training_panel(net,out):
    maps=bank(TRAIN);chosen=[]
    for family in sorted({r["family"] for r in maps}):
        cohort=[r for r in maps if r["family"]==family]
        chosen.extend(sorted(cohort,key=lambda r:hashlib.sha256(("54001/"+r["name"]).encode()).digest())[:40])
    write(out/"names.json",[r["name"] for r in chosen])
    found=[]
    for m in chosen:
        row,_=episode(m,net,"off");append(out/"episodes.jsonl",row)
        if row["certified"]:
            if row["success"]:raise ValueError("false positive on train")
            found.append(row["name"])
    write(out/"result.json",dict(maps=len(chosen),positive=len(found),names=found))


def train(out,net,opt,rng,start,end,pilot):
    maps=bank(TRAIN)
    chosen=set(json.loads((RUN/"C02d/names.json").read_text(encoding="utf-8")))
    pos=set(json.loads((RUN/"C02d/result.json").read_text(encoding="utf-8"))["names"])
    if not pos:raise ValueError("no training certificates")
    regular=[r for r in maps if r["name"] not in chosen]
    by={f:[r for r in maps if r["name"] in pos and r["family"]==f] for f in sorted({r["family"] for r in maps if r["name"] in pos})}
    fixed=initial();fixed.load_state_dict(torch.load(RUN/"C01/frozen.pt",map_location="cpu",weights_only=True))
    mode=NAMES[int(net.variant)]
    for u in range(start,end+1):
        batch=[]
        for j in rng.integers(len(by),size=8):
            arr=by[list(by)[j]];batch.append(arr[rng.integers(len(arr))])
        batch.extend(regular[j] for j in rng.integers(len(regular),size=2))
        before=[p.detach().clone() for p in net.select.parameters()];panels=[];advantages=[]
        opt.zero_grad()
        for row in batch:
            baseline,_=episode(row,fixed,mode);sample,items=episode(row,net,mode,rng)
            advantage=sample["reward"]-baseline["reward"];advantages.append(advantage)
            append(out/"train.jsonl",dict(update=u,baseline=baseline,sampled=sample,advantage=advantage))
            if not items:continue
            ctx,prior,mask,a=zip(*items)
            args=[torch.as_tensor(np.stack(z),device="cuda") for z in (ctx,prior,mask)]
            dest=torch.tensor(a,device="cuda")[:,None];logits=net(*args)
            loss=-advantage*(logits/.7).log_softmax(-1).gather(1,dest).sum()/len(batch);loss.backward()
            panels.append(([v[:12] for v in args],logits[:12].detach()))
        norm=float(torch.nn.utils.clip_grad_norm_(net.select.parameters(),1.));opt.step()
        with torch.no_grad():
            dw=max(float((p-q).abs().max()) for p,q in zip(net.select.parameters(),before))
            dp=max((float(((net(*a)/.7).softmax(-1)-(p/.7).softmax(-1)).abs().max()) for a,p in panels),default=0.)
        append(out/"updates.jsonl",dict(update=u,weights=dw,physical_probabilities=dp,gradient=norm,advantages=advantages,peak=torch.cuda.max_memory_reserved()))
        if u in (8,16,32):torch.save(net.state_dict(),out/f"rl-{u:02}.pt")
        if pilot and min(dw,dp)>0:break
        if pilot and u==end:raise ValueError("no demonstrable RL update")
    torch.save(dict(net=net.state_dict(),opt=opt.state_dict(),rng=rng.bit_generator.state,update=u),out/"resume.pt")


def main():
    parser=argparse.ArgumentParser();parser.add_argument("tag",choices=("C-ARCH","C-MATH","C00","C01","C02d","C02p","C02t","C03"))
    tag=parser.parse_args().tag;out=RUN/tag;out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1);torch.manual_seed(54003)
    write(out/"inputs.json",dict(files={p.name:s for p,s in PINS.items()},code={p.name:sha(p) for p in HERE.glob("*.py")}))
    if tag=="C-ARCH":census(out);return
    if tag=="C-MATH":math_check(out);return
    net=initial()
    if tag=="C00":evaluate(net,"off",out,"g05")
    elif tag=="C01":
        best=None
        for i,mode in enumerate(NAMES):
            s=evaluate(net,mode,out,mode);order=(s["score"],-s["steps"])
            if best is None or order>best:
                best=order;net.variant.fill_(i);torch.save(net.state_dict(),out/"frozen.pt")
                write(out/"selection.json",dict(mode=mode,score=s["score"],steps=s["steps"]))
    elif tag=="C02d":training_panel(net,out)
    elif tag in ("C02p","C02t"):
        net.load_state_dict(torch.load(RUN/"C01/frozen.pt",map_location="cpu",weights_only=True))
        net.select.cuda();opt=torch.optim.Adam(net.select.parameters(),lr=.004);rng=np.random.default_rng(54003);start=1
        if tag=="C02t":
            chk=torch.load(RUN/"C02p/resume.pt",weights_only=True,map_location="cpu")
            net.load_state_dict(chk["net"]);opt.load_state_dict(chk["opt"]);rng.bit_generator.state=chk["rng"];start=chk["update"]+1
        train(out,net,opt,rng,start,5 if tag=="C02p" else 32,tag=="C02p")
    else:
        best=None
        for u in (8,16,32):
            path=RUN/"C02t"/f"rl-{u:02}.pt";net.load_state_dict(torch.load(path,weights_only=True,map_location="cpu"))
            s=evaluate(net,NAMES[int(net.variant)],out,f"rl-{u:02}");order=(s["score"],-s["steps"])
            if best is None or order>best:
                best=order;(out/"frozen.pt").write_bytes(path.read_bytes())
                write(out/"selection.json",dict(update=u,score=s["score"],sha=sha(path)))


if __name__=="__main__":main()
