"""Deliberate legal out-and-back detours create physically reached low-reserve training states."""
import argparse,json
from collections import Counter
from banks import HERE,bank,save
from common import MOVES,Status,prefix,advance,clone,parent_action,previous
from collect import Teacher,phase
from maze.grid import destination
def detour(e,h):
    v=e.view;x,y=v.position;m=v.memory
    if m[y][x] in "FRB":return None
    options=[]
    for a,move in enumerate(MOVES):
        q=destination(v.memory,v.position,move)
        if q and m[q[1]][q[0]]==".":
            novel=sum(m[j][i]=="?" for j in range(q[1]-1,q[1]+2) for i in range(q[0]-1,q[0]+2))
            options.append((novel,a))
    if not options:return None
    _,a=min(options);back=(2,3,0,1,6,7,4,5)[a]
    oracle=Teacher(e.level)
    def viable(k):
        left=oracle.remaining(v.position,e.fuel-2*k,e.health-k,e.steps+2*k)
        return left<10**7 and e.steps+2*k+left<=e.limit
    if not viable(0):return None
    lo=0;hi=min((e.fuel-1)//2,e.health-1)+1
    while lo+1<hi:
        mid=(lo+hi)//2
        if viable(mid):lo=mid
        else:hi=mid
    if lo<2:return None
    # At the boundary, the full-map shortest remaining solution still exists.
    # Every stock change comes from an actual movement of the original engine.
    loop=[a,back]*lo;start=e.steps
    for b in loop:h=advance(e,b)
    assert e.steps==start+len(loop) and e.status is Status.RUNNING and min(oracle.scores(e))<10**8
    return h,loop
def tail(e,h):
    seq=bytearray()
    while e.status is Status.RUNNING:
        a=parent_action(e.view,h);seq.append(a);h=advance(e,a)
    return dict(actions=seq.hex(),outcome=e.status.name)
def main():
    ap=argparse.ArgumentParser();ap.add_argument("split");ap.add_argument("--limit",type=int,default=400);a=ap.parse_args()
    records=list(map(json.loads,(HERE/(a.split+"-base.jsonl")).read_bytes().splitlines()))
    maps=bank(a.split);dst=HERE/(a.split+"-aug.jsonl")
    data=[] if not dst.exists() else list(map(json.loads,dst.read_bytes().splitlines()));seen={r["geometry"] for r in data}
    with dst.open("a",encoding="utf8") as f:
        for r in records:
            if len(data)>=a.limit:break
            if r["geometry"] in seen or not r["successful"]:continue
            rr=maps[r["index"]];full=bytes.fromhex(r["base"]["actions"])
            for sc in r["successful"]:
                n=sc["step"];e,h=prefix(rr,full[:n]);res=detour(e,h)
                if res is None:continue
                h,loop=res;state=phase(e);result=tail(e,h)
                item=dict(geometry=rr["geometry"],name=rr["name"],index=r["index"],original_step=n,prefix=(full[:n]+bytes(loop)).hex(),
                          loop_n=len(loop)//2,state=state,base=result,matched=dict(prefix=full[:n].hex(),actions=full[n:].hex(),outcome="SUCCESS"))
                data.append(item);f.write(json.dumps(item,separators=(",",":"))+"\n");f.flush();break
            if data and len(data)%20==0:print(a.split,len(data),sum(x["base"]["outcome"]!="SUCCESS" for x in data),flush=True)
    counts=Counter(q["base"]["outcome"] for q in data);save(dst.with_suffix(".summary.json"),dict(n=len(data),outcomes=dict(counts)))
if __name__=="__main__":main()
