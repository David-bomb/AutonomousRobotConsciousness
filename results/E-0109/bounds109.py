from compare109 import *
from early109 import EARLY
from fixed109 import DIAG
def check_aux():
    r=read(EARLY/"result.json")
    check(r["registration"]==digest(EARLY/"registration.json"),"Early")
    tables={}
    service={}
    for arm in ARMS:
        b=read(NATIVE/arm/"first680.json")["best"]
        check(sha(pack({k:v["record"]["commands"] for k,v in b.items()}))==r["arms"][arm]["sha"],"Independent cutoff")
        if arm!="hist":
            out=DIAG/arm
            m=read(out/"result.json")
            check(m["registration"]==digest(out/"registration.json") and len(m["receipts"])==771,"Selection")
            for t,h in m["receipts"].items():
                p=filesame(out/"tasks"/(t+".json"),h)
                v=read(p)
                if v.get("file"):filesame(p.with_suffix(".npz"),v["file"])
            tables[arm]=dict(verification=digest(out/"result.json"),summary=m["summary"],stats=m["stats"])
        tdata=K/"additional"/arm
        src=read(tdata/"data.json")
        receipts=src["receipts"]
        by_id={}
        for t in r["links"]:
            p=read(filesame(tdata/"parents"/(t+".json"),receipts[t]))
            for pair in p["service"]["pairs"]:
                for k in ("safe","hard"):
                    z=pair[k]
                    by_id[z["task"]["task_id"]]=dict(task=t,band=k,source=z["source_index"],commands=z["record"]["commands"])
        if arm=="hist":
            only={k:v for k,v in by_id.items() if v["source"]==9}
            check(len(only)==9 and len(set(v["task"] for v in only.values()))==5,"Service source")
        service[arm]=dict(common=sorted(by_id.keys()&only.keys()),same_commands=sorted(t for t in by_id.keys()&only.keys() if by_id[t]["commands"]==only[t]["commands"]),
              same_tenth=sorted(t for t in by_id.keys()&only.keys() if by_id[t]["source"]==9),parents_in_pairs=sorted(set(r["links"])&set(src["service"]["parents"])))
    return dict(early=digest(EARLY/"result.json"),diagnostic=tables,service=service)
def main():
    dep={}
    for tag in ("R39","X32"):
        u=W[tag]["parent"]
        p=path(tag).parent/"summary.json"
        record=read(p)
        w=read(line)["weights"]
        check(record["config"]["source_weights"]==w[u]["sha256"]==digest(path(u)) and record["weights"]==w[tag]["sha256"]==digest(path(tag)),"Parent")
        dep[tag]=dict(parent=u,initial=w[u]["sha256"],summary=name(p),file=digest(p),config=record["config"],weights=digest(path(tag)))
    check(dep["R39"]["initial"]==read(OUT/"S38.json")["results"]["2048"]["runs"]["archive"]["weights"],"R39")
    m=check_aux()
    print("retained of 9",[(k,len(v["common"]),len(v["same_commands"]),len(v["same_tenth"])) for k,v in m["service"].items()],flush=True)
    by={}
    for k,j in selected.items():
        p=read(OUT/(k+".json"))
        q=p["results"][str(p["threshold"])]["delta"]["old_new"]
        by[k]=dict(task=q["streams"]["tasks"]["first_change"],command=q["streams"]["actions"]["first_change"],optimizer=q["streams"]["optimizer"]["first_change"],
                    preexisting_first_affected=j["first"],net=q["net"]["different"],historical=p["inputs"]["historical"])
    check(all(v["net"] and v["command"] for v in by.values()),"Sources")
    print("first action changes",Counter(v["command"]for v in by.values()),"before accepted",sum(v["command"]<v["preexisting_first_affected"] for v in by.values()),flush=True)
    bind(OUT/"bounds.json",dict(code=digest(Path(__file__)),dependencies=dep,streams=by,**m))
if __name__=="__main__":main()
