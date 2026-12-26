"""Paired partial replacement with fixed other branches. No mixture of two tapes within a source."""
from offline109 import *
from functools import lru_cache
from collections import Counter
import itertools
SUP=K/"support-v1"
NATIVE=K/"native"
@lru_cache(maxsize=1)
def sup():
    return read(filesame(SUP/"manifest.json",read(SUP/"seal.json")["manifest"]))
def support(p):
    return filesame(p,sup()["files"][name(p)])
def baseline():
    a=read(oldfile(F/"native-archive-256/result.json"))
    b=read(oldfile(F/"service-cut-native-bank/result.json"))
    check(len(a["prefixes"])==134 and {k:v["prefix"] for k,v in sup()["cut"].items()}==b["prefixes"],"cutoffs")
    return a,b

def summarize_new(home,limit=None):
    prev=None
    h=hashlib.sha256()
    g=0
    closes={}
    for p in sorted((home/"generations").glob("*/COMMIT")):
        path0=p.parent
        key=p.read_text()
        receipt=read(filesame(path0/"receipt.json",key))
        if prev is not None:check(prev==receipt["parent"],"Chain")
        prev=key
        raw=filesame(path0/"groups.jsonl",receipt["segment"]).read_bytes()
        h.update(raw)
        g+=raw.count(b"\n")
        check(h.hexdigest()==receipt["prefix"] and g==receipt["end"]["groups"],"Groups")
        if receipt["closed"]:closes[receipt["budget"]]=dict(prefix=h.hexdigest(),groups=g,commands=receipt["end"]["commands"],key=key)
        if limit and receipt["closed"] and receipt["budget"]==limit:break
    if not limit:check(prev==read(home/"closed.json")["key"],"End "+home.name)
    return closes
def tape(home):
    for p in sorted((home/"generations").glob("*/COMMIT")):
        path0=p.parent
        r=read(filesame(path0/"receipt.json",p.read_text()))
        with filesame(path0/"groups.jsonl",r["segment"]).open("rb") as f:yield from f
def check_record(course,row,r):
    p=course.CourseRide(row)
    for i,c in enumerate(r["commands"],1):check(p.step(int(c))[1]==(i==r["steps"]),"End")
    a=p.record()
    check(a["success"] and all(r[k]==v for k,v in a.items()),"Replay "+row["name"])
    return a
def extras(task_by_name):
    for k in ("second-observed-reversal/result.json","observed-eight-actions/result.json","achieved-prefix-native/result.json"):
        for t,v in read(support(F/k))["best"].items():yield t,v.get("record",v),k,t
    for t,h in read(support(F/"achieved-prefix-release/result.json"))["files"].items():
        f=filesame(support(F/"achieved-prefix-release/cases"/(t+".json")),h)
        for i,r in read(f)["native_records"].items():yield t,r,"release",[t,i]
    for x in read(support(F/"service-specialists/result.json"))["summaries"]:
        for p in sorted((F/"service-specialists"/x/"train").glob("*.json")):
            for r in read(support(p)):yield task_by_name[r["name"]],r,"greedy-"+x,p.relative_to(F).as_posix()
    for p in sorted(D/k for k in sup()["files"] if "/service-source-transfer/candidates/" in k and Path(k).parent.name in ("fit","selection")):
        for r in read(support(p)):yield task_by_name[r["name"]],r,"mixture",p.relative_to(F).as_posix()
def supplement():
    r={t:dict(record=q["record"],source="add22",locator=[q["actor"],q["replicate"]]) for t,q in read(oldfile(F/"remaining-native-rollouts/result.json"))["new"].items()}
    m=read(oldfile(F/"reverse-native-expansion/data.json"))
    evidence=read(oldfile(F/"reverse-unreached-exploration/result.json"))["cases"]
    for t in m["selected"]:
        p=oldfile(F/"reverse-unreached-exploration/cases"/(t+".json"))
        y=read(filesame(p,evidence[t]))
        a=[x for x in y["forward"] if x["success"]]
        b=[x["native"] for x in y["inverse"] if x["native"] and x["native"]["success"]]
        check(t not in r,"Repeat")
        r[t]=dict(record=min(a or b,key=lambda q:(q["steps"],q["commands"])),source="add46")
    check(len(r)==68,"Additions")
    return r
def initial(arm):
    a=read(support(F/"native-exposure/success-inventory.json"))["best"]
    if arm=="new":a=read(oldfile(G/"material/confirmed/groups-native.json"))
    init={tid:dict(source="previous",record=z) for tid,z in a.items()}
    for p,k in (("orientation-exploration/expansion-result.json","new_native_wins"),("leader-reexploration/complete.json","additional_native")):
        for t,z in read(support(F/p))[k].items():
            if t not in init or (z["native"]["steps"],z["native"]["commands"])<(init[t]["record"]["steps"],init[t]["record"]["commands"]):
                init[t]=dict(source="previous",record=z["native"])
    if arm!="new":check(len(init)==655,"655")
    return init
def sources(arm,cut):
    donors={}
    if arm!="hist":
        for tag in [*selected,"H33"]:
            k=Path(mount()["branches"][tag]["path"]).name
            root=BR/(tag+"-"+arm)
            b=cut[k]["budget"]
            end=summarize_new(root)[b]
            donors[k]=(root,end)
        # Entire untouched branches, including both late R34 tapes, are data controls.
        if arm=="new":
            for k in ("grpo-g4-grpo-s95002-family-fixed","grpo-g4-grpo-s95002-family-fixed-r2"):
                n=cut[k]["groups"]
                h=hashlib.sha256()
                for raw in itertools.islice(tape(G/"A"),n):h.update(raw)
                donors[k]=(G/"A",dict(prefix=h.hexdigest(),groups=n,commands=json.loads(raw)["commands"]))
    return donors
def diff(a,b):
    joint=set(a)&set(b)
    return dict(common=len(joint),gained=sorted(set(b)-set(a)),lost=sorted(set(a)-set(b)),
        different_commands=sorted(t for t in joint if a[t]["record"]["commands"]!=b[t]["record"]["commands"]))
def calculate(arm):
    check(arm in ARMS,"arm")
    setup()
    from protocol import course
    train=train_rows()
    task_by_name={v["name"]:t for t,v in train.items()}
    a,b=baseline()
    cut=sup()["cut"]
    sub=sources(arm,cut)
    counts=Counter()
    root=NATIVE/arm
    first=K/"first"/arm
    file=read(first/"result.json")
    check(not file["fail"],"Teachers")
    plan=dict(script=digest(Path(__file__)),archive=digest(SEAL),extra=digest(SUP/"seal.json"),arm=arm,
        first=digest(first/"result.json"),substitutions={k:dict(root=name(v[0]),end=v[1]) for k,v in sub.items()},
        fixed_tapes=sorted(set(cut)-set(sub)),added="Fixed 227, auxiliary and 22+46 candidates when missing. Changed first teachers, H33, 16 tapes and for new E106 matched groups. Other whole tapes remain fixed.")
    reg=bind(root/"registration.json",plan)
    def observe(t,r,src,loc):
        check(train[t]["name"]==r["name"] and train[t]["feasible_length"]==r["shortest"],"Identity "+t)
        counts["trips"]+=1
        counts["commands"]+=r["steps"]
        if not r["success"]:return
        counts["wins"]+=1
        if t not in best or (r["steps"],r["commands"])<(best[t]["record"]["steps"],best[t]["record"]["commands"]):
            best[t]=dict(record=r,source=src,locator=loc)
    def scan(k,before,after):
        if before==after["groups"]:return
        h=hashlib.sha256()
        if k in sub:stream=tape(sub[k][0])
        else:stream=support(F/"runs"/k/"groups.jsonl").open("rb")
        try:
            for i,line in enumerate(itertools.islice(stream,after["groups"]),1):
                h.update(line)
                if i<=before:continue
                q=json.loads(line)
                check(i==q["group"],"position")
                if q["task"] in train:
                    for j,r in enumerate(q["rides"]):observe(q["task"],r,"online",[k,i,j])
            check(i==after["groups"] and h.hexdigest()==after["prefix"] and q["commands"]==after["commands"],k)
        finally:stream.close()
    def close(stage,expected):
        for t,z in best.items():z["record"]=check_record(course,train[t],z["record"])
        if arm=="hist" and expected is not None:
            bad=[t for t,w in best.items() if w!=expected.get(t)]
            check(best==expected,("inventory",stage,len(best),len(bad),bad[:2],str(best[bad[0]])[:180] if bad else ""))
        print(arm,stage,len(best),counts,flush=True)
        return bind(root/(stage+".json"),dict(registration=reg,best=best,counts=dict(counts),difference=diff(expected,best) if expected is not None else {}))
    best=initial(arm)
    end={}
    for k,v in sorted(a["prefixes"].items()):
        if k in sub:
            check(v["groups"]==cut[k]["groups"],"Independent prefix "+k)
            v=sub[k][1]
        scan(k,0,v)
        end[k]=v["groups"]
    for t in sorted(train):
        d=read(filesame(first/"tasks"/(t+".json"),file["files"][t]))
        sampled=d["base"]["new"]
        for j,r in enumerate([sampled["greedy"],*sampled["sampled"]]):observe(t,r,"sampled34",j)
        for z in ("old","new"):
            for j,r in enumerate(d["case"][z]):observe(t,r["record"],"switched",[z,j])
    early=close("first680",a["best"])
    old=best
    best={t:dict(record=v["record"],source="original680") for t,v in old.items()}
    for k,v in sorted(cut.items()):
        if k in sub:v=sub[k][1]
        scan(k,end.get(k,0),v)
    for args in extras(task_by_name):observe(*args)
    late=close("next703",b["best"])
    for t,z in list(best.items()):
        if z["source"]=="original680":best[t]=old[t]
    add=supplement()
    for t,v in add.items():best.setdefault(t,v)
    if arm=="hist":check(len(best)==771,"original")
    full=close("pool",None)
    links={v["branch"]:k for k,v in selected.items()}
    tmap={t:links[z["locator"][0]] for t,z in best.items() if z["source"]=="online" and z["locator"][0] in links}
    if arm=="hist":
        hist={v["task"] for v in read(oldfile(S/"data.json"))["parents"]}
        q=read(I/"next.json")["inputs"][S.name]["exposure"]
        check(set(tmap)&hist==set(q) and len(q)==24 and sum(q.values())==16717,"Historical attribution")
    bind(root/"result.json",dict(registration=reg,early=early,late=late,pool=full,links=tmap,available=len(best)))
if __name__=="__main__":
    for arm in sys.argv[1:]:calculate(arm)
