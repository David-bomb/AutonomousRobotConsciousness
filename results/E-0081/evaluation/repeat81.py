"""Independent M05 evaluator. Only E18-dev enters Environment."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parents[1];ROOT=HERE.parents[1]
sys.path.insert(0,str(HERE))
from actor81 import BlindView,MOVES,load_policy,torch
from maze.environment import Environment,Status
from maze.levels import Level


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def get(path):return json.loads(path.read_bytes())
def rows(path):return [json.loads(l) for l in path.read_bytes().splitlines()]


def main():
    out=HERE/"evaluation/M05";out.mkdir(exist_ok=False);handoff=get(HERE/"handoff.json")
    dev=ROOT/"results/E-0018/data/dev.jsonl";weights=ROOT/handoff["weights"];reference=ROOT/handoff["reference"]
    assert ROOT/handoff["dev_path"]==dev and sha(dev)==handoff["dev_sha"]=="c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537"
    assert sha(weights)==handoff["sha"] and sha(ROOT/handoff["base"])==handoff["base_sha"]
    assert sha(reference)==handoff["files"][reference.relative_to(ROOT).as_posix()]
    # Recompute the registered selection from complete map rows, without using the author's summary totals.
    chosen=handoff["calibrated"];pairs={a:rows(HERE/"runs/M04"/(a+".jsonl")) for a in (chosen,"RL")}
    def criterion(a):return sum(r["success"] for r in pairs[a]),-sum(r["steps"] for r in pairs[a] if r["success"])
    assert max((chosen,"RL"),key=criterion)==handoff["selected"]
    expected={r["name"]:r for r in rows(reference)};cases=rows(dev);assert len(cases)==len(expected)==100
    torch.set_num_threads(1);mismatches=[];counts=dict(n=0,steps=0,success=0,switches=0,choices=0,ties=0);families={}
    with (out/"episodes.jsonl").open("x",encoding="utf-8") as file,torch.inference_mode():
        for c in cases:
            agent=load_policy(weights);env=Environment(Level.parse("\n".join([c["name"],f'{c["fuel"]} {c["health"]}',*c["grid"]])))
            commands=[];base=[];op=[];ties=[]
            while env.status is Status.RUNNING:
                view=BlindView.observe(env.view);move=agent(view);a=MOVES.index(move)
                x,d,g,ids=agent.encoder.encode(view);scale=np.float32(agent.c)
                b=np.full(8,-np.inf,np.float32)
                for j in ids:b[j]=np.float32(np.float32(scale*d[j])+(np.float32(.8) if j==g else np.float32(0)))
                z=agent.head(torch.from_numpy(x),torch.from_numpy(b)).numpy()
                winners=np.flatnonzero(z==z.max());assert a==int(winners[0])
                if len(winners)>1:ties.append([env.steps,winners.tolist(),a])
                op.append("1" if len(ids)>1 else "0");commands.append(str(a));base.append(str(g));env.step(move)
            yes=int(env.status is Status.SUCCESS)
            row=dict(name=c["name"],family=c["family"],scale=float(agent.c),moves="".join(commands),
                steps=env.steps,status=env.status.name,success=yes,refuels=env.refuels,repairs=env.repairs,
                reward=yes-.0005*min(env.steps,200),guard_moves="".join(base),opportunities="".join(op),
                choices=op.count("1"),switches=sum(a!=b for a,b in zip(commands,base)),ties=ties)
            different=[k for k in set(row)|set(expected[c["name"]]) if row.get(k)!=expected[c["name"]].get(k)]
            if different:mismatches.append(dict(name=c["name"],fields=different))
            file.write(json.dumps(row)+"\n");file.flush();counts["n"]+=1;counts["ties"]+=len(ties)
            for k in ("steps","success","switches","choices"):counts[k]+=row[k]
            families[c["family"]]=families.get(c["family"],0)+yes
    result=dict(**counts,selected=handoff["selected"],weights=sha(weights),reference=sha(reference),
        compared_fields=sorted(row),by_family=families,mismatches=mismatches,exact=not mismatches)
    (out/"result.json").write_text(json.dumps(result,indent=2),encoding="utf-8");print(result)
    if mismatches:raise SystemExit(1)


if __name__=="__main__":main()
