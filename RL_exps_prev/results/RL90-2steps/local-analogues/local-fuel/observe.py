"""Real W9 prefixes. Labels are written separately from all public inference inputs."""
import json,sys,time
from common import HERE,rows,env,step,Status,q9,legal,snapshot,sha,read,write
from controller import domain
def run(stage):
    if int(stage.split("-")[-1])>=106:assert (HERE/"choice.json").is_file()
    bank=rows(stage);out={};count=0;start=time.perf_counter()
    for r in bank:
        p=HERE/("prefixes-"+stage)/(r["name"]+".json")
        if not p.exists():
            e=env(r);old=(None,None);word="";events=[];taken=set()
            while e.status is Status.RUNNING and e.steps<64 and len(events)<4:
                v=e.view;own=int(q9(v,old).argmax())
                if v.position not in taken and domain(v,old):
                    taken.add(v.position);correct=[];d=e._lengths["F"]
                    for a in legal(v):
                        k=tuple(x+y for x,y in zip(v.position,__import__("common").MOVES[a].value))
                        if d[k]<v.fuel_distance:correct.append(a)
                    assert correct;events.append(dict(step=e.steps,prefix=word,view=snapshot(v),old=old,own=own,legal=legal(v),decreasing=correct,slack=v.fuel-v.fuel_distance))
                old=step(e,own);word+=str(own);x,y=e.position
                if e.level.grid[y][x]=="F":break
            write(p,dict(name=r["name"],geo=r["geometry"],prefix=word,events=events))
        z=read(p);assert z["geo"]==r["geometry"];out[r["geometry"]]=sha(p);count+=len(z["events"])
    write(HERE/(stage+"-prefix.json"),dict(maps=len(bank),states=count,files=out,seconds=time.perf_counter()-start))
    print(stage,len(bank),count,flush=True)
if __name__=="__main__":
    for arg in sys.argv[1:]:run(arg)
