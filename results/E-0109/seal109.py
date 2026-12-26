"""Final read-back. Both pre-run archives and each source reference must be intact."""
from compare109 import *
from verified109 import verify
from datetime import datetime,timezone
def comparison_checks():
    setup()
    tags=["S37","H29","H33",*selected,"S38"]
    manifest=mount()
    summary={}
    totals=Counter()
    for tag in tags:
        target=OUT/(tag+".json")
        if not target.exists():compare(tag)
        m=read(target)
        check(m["code"]==digest(K/"compare109.py") and m["threshold"]==manifest["branches"][tag]["selected"],"comparison")
        t=m["results"][str(m["threshold"])]
        delta=t["delta"]["old_new"]
        paired=delta["paired"]
        check(paired["b"]-paired["a"]==len(paired["gained"])-len(paired["lost"]),"Pair count")
        s=dict(original=t["runs"]["archive"]["dev"],anchor=t["runs"].get("hist",{}).get("dev"),budget=m["threshold"],
                  old=paired["a"],new=paired["b"],gain=len(paired["gained"]),loss=len(paired["lost"]),same=paired["identical"],
                  parameters_changed=delta["net"]["different"],end={},inputs=m["inputs"])
        if tag in selected:
            totals.update(used=m["inputs"]["historical"],zero=m["inputs"]["zero"],sources=1,changed_weights=int(m["inputs"]["weights_changed"]),
                changed_streams=int(m["inputs"]["commands_changed"]),changed_tasks=int(m["inputs"]["tasks_changed"]))
        for arm in m["arms"]:
            label=tag+"-"+arm
            reg=BR/label/"registration.json"
            end=BR/label/"closed.json"
            chk=K/"checked"/(label+".json")
            v=read(chk)
            check(v["driver"]==digest(K/"verify109.py") and v["end"]==digest(end) and read(end)["registration"]==digest(reg),"Checked")
            pts=v["points"]
            final=pts[str(max(map(int,pts)))]
            totals.update(repeats=1,generations=v["generations"],dev=len(pts)*100,updates=final["updates"])
            if "commands" in final:
                totals.update(online=1,commands=final["commands"],groups=final["groups"],trips=final["counters"]["trips"],
                             positive=final["counters"]["positive_norms"],zero_norm=final["counters"]["zero_norms"])
                if tag in selected:
                    totals.update({"commands_"+arm:final["commands"],"groups_"+arm:final["groups"],"updates_"+arm:final["updates"],"trips_"+arm:final["counters"]["trips"]})
            else:totals.update(students=1,ce_updates=final["updates"],draws=96*final["updates"],positive=final["positive_norms"],zero_norm=final["updates"]-final["positive_norms"])
            s["end"][arm]=dict(peak=pts[str(m["threshold"])],last=final,registered=digest(reg),closed=digest(end),checked=digest(chk))
        summary[tag]=s
    check(totals["repeats"]==44 and totals["sources"]==16 and totals["updates"]==totals["positive"]+totals["zero_norm"],"Run table")
    return summary,totals

def seals():
    verify()
    filesame(SUP/"sources.zip",read(SUP/"seal.json")["archive"])
    with zipfile.ZipFile(SUP/"sources.zip") as z:
        check(z.read("manifest.json")==pack(sup()),"Support manifest")
        for p,h in sup()["files"].items():check(sha(z.read(p))==h==digest(D/p),p)
    print("Both pre-runs intact",flush=True)

def finish():
    summary,totals=comparison_checks()
    seals()
    roots={}
    for arm in ARMS:
        roots[arm]={}
        for stage in ("first","second","side","native","additional"):
            path0=K/stage/arm/("sampling.json" if stage=="additional" else "result.json")
            roots[arm][stage]=digest(path0)
        if arm!="hist":
            reg=read(NATIVE/arm/"registration.json")
            for key,entry in reg["substitutions"].items():
                if entry["root"]==name(G/"A"):continue
                home=D/entry["root"]
                check(entry["end"]==summarize_new(home)[sup()["cut"][key]["budget"]],"Source cut")
            check(len(reg["fixed_tapes"])+len(reg["substitutions"])==161,"Population")
    files={name(p):digest(p) for p in [*sorted(OUT.glob("*.json")),*sorted(K.glob("*.py")),*sorted((K/"preflight").glob("*.json")),
        SEAL,SUP/"seal.json",K/"history.json",K/"decisions/old.json",K/"decisions/new.json",oldfile(DEV),oldfile(V)]}
    check(all((OUT/(k+".json")).is_file() for k in ("side","additional","first","second")),"Attribution")
    check(read(OUT/"side.json")["arms"]["hist"]["selected_draws"]==16717,"History")
    bind(K/"complete.json",dict(study="E-0109",totals=totals,results=summary,files=files,roots=roots,
           note="Partial controlled replacement of inputs. Archived and paired strict runs on E-0018 dev. No new nomination or continuation to M1."))
    print("Complete",totals,digest(K/"complete.json"),flush=True)
if __name__=="__main__":finish()
