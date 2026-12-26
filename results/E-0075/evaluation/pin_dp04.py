"""Verify the frozen DP03 P ranking, trained arms and every reachable file used for inference."""
from hashlib import sha256
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
BR=HERE.parent
ROOT=BR.parents[1]
RUN=BR/"runs"
DEVSHA="c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537"

def read(p):
    return json.loads(p.read_bytes())

def sha(p):
    return sha256(p.read_bytes()).hexdigest()

def assess(tag,weight,names,result):
    path=RUN/"DP03"/(tag+".jsonl")
    rows=[json.loads(line) for line in path.read_bytes().splitlines()]
    assert len(rows)==len(names)==100 and {r["name"] for r in rows}==names
    assert all(len(r["moves"])==r["steps"]==sum(r["reasons"].values()) and r["success"]==(r["status"]=="SUCCESS") for r in rows)
    primary=result["candidates"][tag]
    wins=[r for r in rows if r["success"]]
    sts=sum(r["steps"] for r in wins)
    assert primary["success"]==len(wins) and primary["win_steps"]==sts and primary["sha"]==sha(weight)
    return dict(score=len(wins),successful_steps=sts,reference_sha256=sha(path),weight_sha256=sha(weight)),{r["name"]:r for r in rows}

def main():
    dev=ROOT/"results/E-0018/data/dev.jsonl"
    assert sha(dev)==DEVSHA
    names={json.loads(line)["name"] for line in dev.read_bytes().splitlines()}
    result=read(RUN/"DP03/result.json")
    ranks=[]
    arms={}
    tables={}
    for arm in "RP":
        for i,k in enumerate(("initial","half","final")):
            tag=arm+"-"+k
            weight=RUN/("DP02t-"+arm)/(k+".pt")
            stats,tab=assess(tag,weight,names,result)
            arms[tag],tables[tag]=stats,tab
            if arm=="P":
                ranks.append(((-stats["score"],stats["successful_steps"],i),k,weight))
    rank,choice,source=min(ranks)
    assert result["selected"]==choice
    frozen=RUN/"DP03/selected.pt"
    assert sha(source)==result["sha"]==sha(frozen)
    ref=RUN/"DP03"/("P-"+choice+".jsonl")
    relative=lambda p:p.relative_to(ROOT).as_posix()
    inputs=read(RUN/"DP03/inputs.json")
    paths=[BR/"actor75.py", BR/"paths75.py"]+[BR.parent/"E-0073"/k for k in ("actor73.py","sampler.py","growth73.dll")]
    runtime={relative(p):inputs["files"][relative(p)] for p in paths}
    e65=BR.parent/"E-0065"
    old=read(e65/"actor-lock.json")
    for k in ("policy_impl.py","tree.py","../E-0018/policy.py","../E-0038/exits.py",
              "../E-0021/conditional/guarded/route_base.py","../E-0021/conditional/guarded/direction_base.py","../E-0021/conditional/guarded/policy_impl.py"):
        runtime[relative((e65/k).resolve())]=old[k]
    runtime["results/E-0021/conditional/runs/G05-u12.pt"]="a48044255ad37f80dc8f14ab406f363513eff776e07473f276849afd06b1c980"
    runtime[relative(frozen)]=sha(frozen)
    assert all(sha(ROOT/k)==h for k,h in runtime.items())
    dll_audit=read(BR.parent/"E-0073/evaluation/CG00-production.json")["pins"]
    assert inputs["files"]["results/E-0073/growth.cpp"]==dll_audit["growth.cpp"]==sha(BR.parent/"E-0073/growth.cpp")
    assert inputs["files"]["results/E-0073/growth73.dll"]==dll_audit["growth73.dll"]
    pair={}
    for a,b in (("P-initial","P-final"),("R-final","P-final"),("R-initial","P-initial"),("R-initial","R-final")):
        x,y=tables[a],tables[b]
        pair[a+"->"+b]=dict(gain=sum(y[k]["success"]>x[k]["success"] for k in names),loss=sum(x[k]["success"]>y[k]["success"] for k in names),
                            different_traces=sum(x[k]["moves"]!=y[k]["moves"] for k in names))
    pins=dict(experiment=BR.name,run="DP04",module="actor75.py",weights=frozen.relative_to(BR).as_posix(),runtime=runtime,
              reference=ref.relative_to(BR).as_posix(),reference_sha256=sha(ref),runner_sha256=sha(HERE/"replay_pinned.py"),
              selection=dict(choice=choice,rank=rank,arms=arms,paired=pair,author_result_sha256=sha(RUN/"DP03/result.json"),
                             cpp_sha256=sha(BR.parent/"E-0073/growth.cpp"),E65_source_lock_sha256=sha(e65/"actor-lock.json")))
    with (HERE/"DP04-pins.json").open("x",encoding="utf-8") as file:
        json.dump(pins,file,indent=2)
        file.write("\n")
    print("Selected",choice,"rank",rank,"sha256",sha(frozen))

if __name__=="__main__":
    main()
