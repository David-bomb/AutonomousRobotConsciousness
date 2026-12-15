from pathlib import Path
import hashlib,importlib,json,os,sys
from itertools import islice

HERE=Path(__file__).resolve().parent
DIP=Path(os.environ.get("DIPLOM_ROOT","C:/Users/David/University/Diplom"))
RUN=DIP/"results/RL90-2steps"
sys.path.insert(0,str(DIP))
SOURCE=DIP/"results/E-0016/sequence/spatial/large.jsonl"
RANGES={"fit":(600,4200),"pick":(10000,10100)}
SEEDS={"hold-1":891129701,"hold-2":891129702}

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def write(path,data):
    tmp=path.with_suffix(".partial")
    tmp.write_text(json.dumps(data,ensure_ascii=False,separators=(",",":"),allow_nan=False),encoding="utf8")
    tmp.replace(path)
def rows(stage):
    if stage in RANGES:
        with SOURCE.open("rb") as f:return [json.loads(x) for x in islice(f,*RANGES[stage])]
    return [json.loads(x) for x in (HERE/(stage+".jsonl")).read_bytes().splitlines()]
def ordered_fit():
    values=rows("fit");order=HERE/"final-order.json"
    if not order.exists():order=HERE/"training-order.json"
    if order.exists():
        lookup={r["name"]:r for r in values}
        return [lookup[name] for name in json.loads(order.read_bytes())["ids"]]
    return sorted(values,key=lambda r:hashlib.sha256(("budget-returns-fit-v1:"+r["geometry"]).encode()).digest())
def register():
    public=HERE/"excluded-before-budget.txt"
    if not public.exists():public=HERE.parent/"excluded-before-budget.txt"
    assert sha(public)=="1bda7179d692dbed0e6d3fd138856d1ce9209c8cbc54e5763b8661ad7a244ae6"
    old=set(public.read_text(encoding="utf8").split())
    assert all(len(g)==64 and set(g)<=set("0123456789abcdef") for g in old)
    for name in ("data/train","sequence/train","sequence/spatial/large"):
        with (DIP/"results/E-0016"/(name+".jsonl")).open("rb") as stream:
            old.update(json.loads(x)["geometry"] for x in stream)
    used=set(old);reg={}
    gen=importlib.import_module("results.ARC-dot.source.ARC-stress-100.make_hard_maps")
    pick=rows("pick");fit=ordered_fit()
    assert len(set(r["geometry"] for r in fit))==len(fit) and not {r["geometry"] for r in fit}&{r["geometry"] for r in pick}
    for stage,seed in SEEDS.items():
        gen.SEED=seed;batch=list(gen.generate(used))
        geom={r["geometry"] for r in batch};assert len(geom)==100 and not geom&used
        for r in batch:r["name"]=f"budget-returns-{seed}-"+r["name"]
        used.update(geom);p=HERE/(stage+".jsonl")
        text="".join(json.dumps(r,separators=(",",":"))+"\n" for r in batch)
        if p.exists():assert p.read_text(encoding="utf8")==text
        else:p.write_text(text,encoding="utf8")
        reg[stage]=dict(seed=seed,rows=[[r["name"],r["geometry"]] for r in batch],sha=sha(p))
    write(HERE/"banks.json",dict(training_ranges=RANGES,train_order="SHA-256 of budget-returns-fit-v1: followed by geometry",
          train_sha=sha(SOURCE),excluded_sha=sha(public),excluded_supplied=len(public.read_text(encoding="utf8").split()),
          excluded_combined=len(old),generator_sha=sha(Path(gen.__file__)),hold=reg))
    print([(k,v["sha"]) for k,v in reg.items()],flush=True)
if __name__=="__main__":register()
