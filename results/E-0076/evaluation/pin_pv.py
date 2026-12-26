"""Check the registered final PPO snapshot, the author's locks and all paired open dev comparisons."""
from hashlib import sha256
import json
from pathlib import Path
HERE=Path(__file__).resolve().parent
BR=HERE.parent
ROOT=BR.parents[1]
def sha(p):
    return sha256(p.read_bytes()).hexdigest()
def read(p):
    return json.loads(p.read_bytes())
def rows(p):
    return [json.loads(s) for s in p.read_bytes().splitlines()]
def main():
    source=BR/"handoff-manifest.json"
    h=read(source)
    pins=h["code_and_data"]
    assert h["weights"]=="runs/P-RT/frozen.pt" and h["dev_reference"]=="runs/P-F/ppo.jsonl"
    assert all(sha(ROOT/k)==v for k,v in pins.items())
    weight=BR/h["weights"]
    ref=BR/h["dev_reference"]
    assert sha(weight)==read(BR/"runs/P-RT/result.json")["sha"]==read(BR/"runs/P-F/result.json")["ppo"]["weights_sha"]
    fm=read(HERE/"F76-P.json")
    assert pins["results/E-0076/prefix76.dll"]==fm["dll_sha256"] and pins["results/E-0076/prefix76.cpp"]==fm["cpp_sha256"]
    dev=ROOT/"results/E-0018/data/dev.jsonl"
    assert sha(dev)==pins["results/E-0018/data/dev.jsonl"]=="c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537"
    assert pins["results/E-0021/conditional/runs/dagger-frozen.pt"]=="a48044255ad37f80dc8f14ab406f363513eff776e07473f276849afd06b1c980"
    names={r["name"] for r in rows(dev)}
    paths={"g05":BR/"runs/P00/g05.jsonl","prefix":BR/"runs/P00/episodes.jsonl","graph":BR/"runs/P-D/graph.jsonl",
           "replay":BR/"runs/P-D/replay.jsonl","ppo":ref}
    lookup={}
    scores={}
    for tag,p in paths.items():
        raw=rows(p)
        assert len(raw)==100 and {r["name"] for r in raw}==names
        assert all(r["steps"]==len(r["moves"]) and r["success"]==(r["status"]=="SUCCESS") for r in raw)
        lookup[tag]={r["name"]:r for r in raw}
        scores[tag]=sum(r["success"] for r in raw)
    assert h["score"]==scores["ppo"]
    paired={}
    for a,b in (("g05","prefix"),("prefix","graph"),("prefix","replay"),("graph","replay"),("replay","ppo"),("g05","ppo")):
        x,y=lookup[a],lookup[b]
        paired[a+" -> "+b]=dict(gain=sum(y[k]["success"]>x[k]["success"] for k in names),loss=sum(x[k]["success"]>y[k]["success"] for k in names),
                                  changed=sum(x[k]["moves"]!=y[k]["moves"] for k in names))
    runtime={k:v for k,v in pins.items() if k.startswith("results/") and Path(k).suffix in (".dll",".pt",".py") and not k.endswith("replay_dev.py")}
    result=dict(experiment=BR.name,run="P-V",module="policy_impl.py",weights=h["weights"],reference=h["dev_reference"],reference_sha256=sha(ref),
                runner_sha256=sha(HERE/"replay_pinned.py"),runtime=runtime,weights_sha256=sha(weight),scores=scores,paired=paired,
                handoff_sha256=sha(source),dev_sha256=sha(dev))
    with (HERE/"P-V-pins.json").open("x",encoding="utf-8") as file:
        json.dump(result,file,indent=2)
    print("Final P-RT",scores,"sha",sha(weight))
if __name__=="__main__":
    main()
