"""Only diagnostic side selection on the exact same 771 original train witnesses. No retraining."""
from inventory109 import *
import side109 as side
import concurrent.futures
DIAG=K/"fixed-routes"
def init(arm,allow):
    side.init(arm,allow)
    side.root=DIAG/arm
    side.pool=read(filesame(NATIVE/"hist/pool.json",read(NATIVE/"hist/result.json")["pool"]))["best"]
def main(arm,workers):
    check(arm in ("old","new"),"Arm")
    root=DIAG/arm
    orig=read(K/"side/hist/result.json")
    cert={read(filesame(K/"side/hist/tasks"/(t+".json"),h))["narrow_geometry"] for t,h in orig["cases"].items()}
    test=read(K/"side"/arm/"result.json")
    m=read(NATIVE/arm/"result.json")
    arm_pool=read(filesame(NATIVE/arm/"pool.json",m["pool"]))["best"]
    old_pool=read(filesame(NATIVE/"hist/pool.json",read(NATIVE/"hist/result.json")["pool"]))["best"]
    reg=bind(root/"registration.json",dict(code=digest(Path(__file__)),paired=digest(K/"side"/arm/"result.json"),driver=digest(K/"side109.py"),
          same_witnesses=read(NATIVE/"hist/result.json")["pool"],arm=arm,teacher=digest(side.files(arm,"second")[1]),
          scope="Only training selection contrast. Unchanged 771 certified witnesses, vary the S37 actor alone. Not used for S38 fits."))
    original={x["task"] for x in orig["parents"]}
    actual={x["task"] for x in test["parents"]}
    retained=set()
    stats=Counter()
    receipts={}
    with concurrent.futures.ProcessPoolExecutor(workers,initializer=init,initargs=(arm,cert)) as wp:
        for i,t in enumerate(wp.map(side.process,sorted(old_pool)),1):
            p=root/"tasks"/(t+".json")
            receipts[t]=digest(p)
            a=read(p)
            check(not a.get("withheld") and a["narrow_geometry"] in cert,"Private")
            if t in arm_pool and arm_pool[t]["record"]["commands"]==old_pool[t]["record"]["commands"]:
                z=read(filesame(K/"side"/arm/"tasks"/p.name,test["cases"][t]))
                check(all(z[k]==v for k,v in a.items() if k!="file"),"Overlap")
                stats.update(exact_agreement=1)
            stats.update(maps=1,choices=a["counterfactual"] is not None,original=a["original"]["success"])
            if "helpful" in a:
                retained.add(t)
                stats.update(helpful=a["helpful"],protective=not a["helpful"])
            if i%250==0:print(arm,i,flush=True)
    check(len(receipts)==771==stats["maps"],"Population")
    old24=read(I/"next.json")["inputs"][S.name]["exposure"]
    summary=dict(positions=len(retained),shared82=len(original&retained),shared24=len(set(old24)&retained),shared_actual=len(actual&retained),
       fixed_only=len(retained-actual),actual_only=len(actual-retained),uncertified_other_layout=len(set(test["withheld"])&retained),
       excluded_different_old82=len(set(test["withheld"])&original&retained))
    print(arm,stats,summary,flush=True)
    bind(root/"result.json",dict(registration=reg,receipts=receipts,summary=summary,stats=stats,selected=sorted(retained)))
if __name__=="__main__":main(sys.argv[1],int(sys.argv[2]))
