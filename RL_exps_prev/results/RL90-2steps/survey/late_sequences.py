"""Find the physical duration of teacher assistance needed at failed late training forks."""
import json
from pathlib import Path
import torch
from late_opportunities import HERE,SOURCE,parent,env_for,clone,prefix,advance,follow,teacher,Status,late


def branch(env,pair,oracle,count):
    moves=bytearray()
    contacts=env.refuels+env.repairs
    while env.status==Status.RUNNING:
        costs=oracle.scores(env)
        assert min(costs)<teacher.INF
        base=parent().adjust(env.view,pair)
        a=max((j for j in range(8) if costs[j]==min(costs)),key=lambda j:(base[j],-j))
        pair=advance(env,a)
        moves.append(a)
        if count==len(moves) or (count=="station" and env.refuels+env.repairs>contacts):break
    tail=follow(env,pair)
    return dict(outcome=tail["outcome"],teacher_steps=len(moves),actions=moves.hex()+tail["actions"])


def main():
    torch.set_num_threads(1)
    raw=SOURCE.read_bytes().splitlines()
    selected=[]
    dst=HERE/"late-sequence-data"
    dst.mkdir(exist_ok=True)
    paths=sorted((HERE/"late-opportunity-data").glob("*.json"))
    assert len(paths)==600
    for path in paths:
        r=json.loads(path.read_bytes())
        t=r["first_irreversible"]
        if t is None:continue
        row=json.loads(raw[r["index"]])
        start=env_for(row)
        actions=bytes.fromhex(r["base"]["actions"])
        env,pair=prefix(start,actions,t)
        stage=("F" if env.refuels else "")+("R" if env.repairs else "")
        activated=late().decide(env.view) is not None
        result=dict(index=r["index"],geometry=r["geometry"],step=t,stage=stage,late=activated)
        if activated:
            oracle=teacher.Teacher(env.level)
            assert oracle.scores(env)[actions[t]]>=teacher.INF
            result["branches"]={str(n):branch(clone(env),pair,oracle,n) for n in (1,3,8,24,"station","finish")}
            assert result["branches"]["finish"]["outcome"]=="SUCCESS"
            for b in result["branches"].values():
                other=clone(env)
                for a in bytes.fromhex(b["actions"]):advance(other,a)
                assert other.status.name==b["outcome"]
        out=dst/path.name
        content=json.dumps(result,separators=(",",":")).encode()
        if out.exists():assert out.read_bytes()==content
        else:out.write_bytes(content)
        selected.append(result)
    totals={k:sum(r.get("branches",{}).get(k,{}).get("outcome")=="SUCCESS" for r in selected)
            for k in ("1","3","8","24","station","finish")}
    data=dict(geometries=600,failures_with_first_loss=len(selected),late=sum(r["late"] for r in selected),
              physical_finishes=totals)
    (HERE/"late-sequences.json").write_text(json.dumps(data,indent=2),encoding="utf8")
    print(data,flush=True)


if __name__=="__main__":main()
