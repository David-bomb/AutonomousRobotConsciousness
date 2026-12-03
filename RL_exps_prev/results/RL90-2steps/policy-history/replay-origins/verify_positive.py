"""Independently restart every accepted training hypothesis from its proposed public origin."""
from collections import Counter
import importlib.util
from common import HERE,SHARED,MOVES,Status,Environment,Level,restore,step,read,write,digest

def main():
    spec=importlib.util.spec_from_file_location("independently_routed_w9",SHARED/"core.py")
    original=importlib.util.module_from_spec(spec);spec.loader.exec_module(original)
    stats={}
    for lane,folder in (("pilot","pilot"),("fit","fit-fields"),("cal","cal-fields")):
        c=Counter()
        for path in sorted((HERE/folder).glob("*.json")):
            row=read(path)
            if "view" not in row:continue
            v=restore(row["view"]);old=tuple(row["previous"]);w=len(v.memory[0]);declared=row["actual"] if lane=="pilot" else row["true_history"]
            items=row["worlds"] if lane=="pilot" else row["evidence"]["maps"]
            for info in items:
                hs=info["history"]["matches"]
                if not hs:continue
                c["worlds"]+=1;c["actual_world_history"]+=declared in hs
                flat=info["flat"];assert digest(flat.encode())==info["sha"]
                grid=tuple(flat[i:i+w] for i in range(0,len(flat),w))
                for a,t,actions in hs:
                    e=Environment(Level("positive witness audit",grid,tuple(a),(v.position[0]+v.dx,v.position[1]+v.dy),v.fuel+t,v.health+t//2))
                    p=(None,None);assert len(actions)==t
                    for letter in actions:
                        actual=original.decide(e.view,p);assert actual==int(letter)
                        p=step(e,actual);c["decisions"]+=1
                    assert e.status is Status.RUNNING and e.view==v and p==old
                    c["histories"]+=1
        stats[lane]=c
    write(HERE/"positive-audit.json",dict(counts=stats,method="fresh canonical Environment per accepted witness; independent closed-loop-worlds W9 dispatch; full Observation and previous F/R equality"))
    print("independent positive replays",stats,flush=True)
if __name__=="__main__":main()
