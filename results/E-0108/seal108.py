"""Final immutable inventory and independent pairing check, after closing all branches."""
from pathlib import Path
from collections import Counter
import json
from core108 import I,D,F,H,BR,STEPS,ARMS,DEV,MARK,ARCH,MAN,read,verify,digest,sha,pack,pinned,check,bind
from train108 import TR,registration,LABELS

def main():
    before=verify()
    check(before["archive"]==ARCH and before["manifest"]==MARK and TR.read_bytes()==pack(registration()),"Archive or protocol")
    for k in ("next","prep"):
        info=read(I/(k+".json"))
        for path,h in info["sha"].items():check(digest(D/path)==h,path)
    for k in ("next","prep","impact","witness"):
        check(read(I/(k+".json"))["script"]==digest(I/(k+"108.py")),k)
    check(read(I/"priorities.json")["source"]==digest(I/"order108.py"),"Ranking")
    diag=read(I/"diagnostics.json")
    recovery=read(I/"recovery.json")
    check(diag["recovery"]==digest(I/"recovery.json") and recovery["script"]==digest(I/"resume108.py")
        and sum(v["restored"] for v in recovery["runs"].values())==378 and
        sum(v["negative"] for v in recovery["runs"].values())==30,"Loader checks")
    check(diag["script"]==digest(I/"recheck108.py") and len(diag["matches"])==3,"Controls")
    paired=read(I/"dev.json")
    check(paired["source"]==digest(I/"assess108.py") and paired["registration"]==digest(TR) and
        paired["dataset"]==digest(pinned(DEV)),"Scores")
    ids=paired["ids"]
    def panel(folder):
        rides=read(folder/"dev/rides.json")
        check(len(rides)==100 and {r["name"] for r in rides}==set(ids),"ID")
        return {r["name"] for r in rides if r["success"]}
    def match(a,b,z):
        check((len(a),len(b),len(a&b),sorted(b-a),sorted(a-b))==
            (z["before"],z["after"],z["both"],z["gained"],z["lost"]),"Pairing")
    total=Counter()
    traces={}
    for tag in BR:
        for b in STEPS[tag]:
            r=paired["results"][tag][str(b)]
            base=panel(BR[tag]/str(b))
            panels={}
            for arm in ARMS:
                label=tag+"-"+arm
                s=r["scores"][arm]
                home=I/"frozen"/label/str(b)
                check(s["rides"]==digest(home/"dev/rides.json") and s["weights"]==digest(home/"weights.pt"),"Frozen file")
                v=read(I/"verified"/(label+".json"))
                p=v["points"][str(b)]
                check(v["source"]==digest(I/"check108.py") and s["net"]==p["parts"]["net"] and
                    p["key"]==s["key"]==read(home/"binding.json")["key"],"Binding")
                panels[arm]=panel(home)
                match(base,panels[arm],s["vs_history"])
                total.update(dev_commands=s["commands"],points=1,maps=100)
                if b==131072:
                    total.update(**p["end"],rides=4*p["end"]["groups"],zero_norms=p["stats"]["zero_norms"])
                    traces[label]=dict(head=p["key"],end=p["end"],parent=MAN["parents"][tag][arm]["sha"])
            for pair,delta in r["pairs"].items():
                a,c=pair.split("_to_")
                match(panels[a],panels[c],delta["dev"])
    check(total["points"]==21 and total["groups"]*2==total["updates"] and total["groups"]*4==total["rides"],"Totals")
    h=Counter()
    for block in diag["matches"].values():h.update(block["delta"])
    hashes={p.relative_to(I).as_posix():digest(p) for p in sorted(I.rglob("*")) if p.is_file()
        and p.name not in ("lock","complete.json") and "__pycache__" not in p.parts}
    print("verified",len(hashes),total,"additional diagnostic",h)
    seal=bind(I/"complete.json",dict(before=before,registration=digest(TR),totals=total,diagnostic=h,branches=traces,hashes=hashes))
    print("SHA-256",seal)
if __name__=="__main__":main()
