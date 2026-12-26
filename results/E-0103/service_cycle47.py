"""Различия по полным наблюдениям при одинаковом или близком числе финишей dev."""
from pathlib import Path
import sys
from service_end46 import analyze
from service_train47 import OUT as BANK,SOURCE
from protocol import DEV,HERE,course,digest,read

def main(folder):
    assert folder.isalnum()
    out=HERE/"cycles47"/folder
    audit=read(HERE/folder/"complete.json")
    origin=read(BANK/"dev.json")
    assert digest(BANK/"dev.json")==read(BANK/"result.json")["dev"]
    source={t["name"]:t for t in read(SOURCE/"dev/rides.json")}
    rows={t["name"]:course.enriched(t) for t in course.assess_rows("dev")}
    assert set(rows)==set(source)==set(origin["details"]) and len(rows)==100
    cache={(k,t["commands"]):origin["details"][k] for k,t in source.items()}
    terms={}
    for v in audit["outcomes"]+audit.get("repeat",[]):
        f=HERE/"runs"/f'grpo-g4-{v["origin"]}-s{v["seed"]}-elite-transfer'/str(v["budget"])
        s=read(f/"summary.json")
        assert digest(f/"weights.pt")==s["weights"] and s["dev"]==v["dev"]
        rides={t["name"]:t for t in read(f/"dev/rides.json")}
        assert set(rows)==set(rides)
        new=[]
        lost=[]
        changed=0
        cycles=stationary=dead=late=0
        for n,t in rides.items():
            key=(n,t["commands"])
            if key not in cache:cache[key]=analyze(rows[n],t)
            data=cache[key]
            assert data["status"]==t["status"]
            changed+=t["commands"]!=source[n]["commands"]
            if t["success"]>source[n]["success"]:new.append(n)
            if t["success"]<source[n]["success"]:lost.append(n)
            if not t["success"]:
                cycles+=int("period" in data)
                stationary+=int(data.get("period")==1)
                dead+=int(data["visits"].get("dead",0)>0)
                late+=int(data["nearest"]<=4)
        assert v["dev"]==47+len(new)-len(lost)
        terms[str(f.relative_to(HERE)).replace(chr(92),"/")]=dict(tape=digest(f/"dev/rides.json"),dev=v["dev"],new=new,lost=lost,
            changed=changed,cycles=cycles,stationary=stationary,dead=dead,within_four=late,commands=sum(t["steps"] for t in rides.values()))
        print(v["origin"],v["budget"],v["dev"],changed,cycles,stationary,dead,late,flush=True)
    course.register(out/"result.json",dict(code=digest(Path(__file__)),bank=digest(DEV),reference=digest(BANK/"dev.json"),phase=digest(HERE/folder/"complete.json"),
        analysis=digest(HERE/"service_end46.py"),data=terms))

if __name__=="__main__":main(sys.argv[1])
