from argparse import ArgumentParser
from collections import Counter
from functools import lru_cache
import json
from banks import HERE,ordered_fit,write
from core import np,env_for,legal,q9,advance,Status,indicators

def offsets(index):
    core=[(0,0),(-2,0),(2,0),(0,-1),(0,1)]
    extra=[((-1,0),(1,0)),((-4,0),(4,0)),((0,-2),(0,2))]
    return core+list(extra[index%3])

def drive(e,forced,tails,policy):
    actions=[forced];prev=advance(e,forced);path=[];result=None;services=[]
    while True:
        x,y=e.position
        symbol=e.level.grid[y][x]
        if symbol in "FR":services.append((e.steps,symbol))
        if e.status is not Status.RUNNING:break
        # After equal observation and wear phase only the remaining time cap can differ.
        # Service history affects the report, so splice the actual recorded service visits separately.
        key=(e.view,prev,e.steps%2)
        hit=tails.get(key)
        if hit is not None:
            same,previous_services,i=hit
            steps=e.steps+same["steps"]-i
            if steps<=e.limit and (same["outcome"]!="LIMIT" or steps==e.limit):
                services.extend((e.steps+j-i,s) for j,s in previous_services if j>i)
                result={**same,"steps":steps,"actions":"".join(map(str,actions))+same["actions"][i:]}
                break
        path.append((key,len(actions)))
        a=policy(e.view,prev);actions.append(a);prev=advance(e,a)
    if result is None:
        result=dict(outcome=e.status.name,steps=e.steps,end=[e.position,e.fuel,e.health],actions="".join(map(str,actions)))
    result["first"]=list(services[0]) if services else None
    result["both"]=len({s for _,s in services})==2
    assert result["steps"]==len(result["actions"])
    for key,i in path:tails[key]=(result,services,i)
    return result

def one(r,index):
    root=env_for(r);allow=legal(root.view)
    record=dict(name=r["name"],geometry=r["geometry"],index=index,tier=r["tier"],family=r["family"],
        native=[r["fuel"],r["health"]],legal=allow,budgets=[])
    if len(allow)<2:return record
    @lru_cache(8192)
    def policy(v,pair):return int(q9(v,pair).argmax())
    tails={}
    for df,dh in offsets(index):
        if not (1<=r["fuel"]+df<=100 and 1<=r["health"]+dh<=100):continue
        env=env_for(r,(df,dh))
        names,x,own,votes=indicators(env.view)
        if not (HERE/"feature-schema.json").exists():write(HERE/"feature-schema.json",names)
        assert set(allow)==set(map(int,x))
        trajectories={}
        for a in allow:
            env.reset()
            trajectories[str(a)]=drive(env,a,tails,policy)
        record["budgets"].append(dict(delta=[df,dh],stock=[r["fuel"]+df,r["health"]+dh],
                                      base=own,votes=votes,features=x,trips=trajectories))
    return record

def main():
    ap=ArgumentParser();ap.add_argument("--cap",type=int,default=1500);args=ap.parse_args()
    pool=ordered_fit();folder=HERE/"fit";folder.mkdir(exist_ok=True)
    for i,r in enumerate(pool[:args.cap]):
        ctl=HERE/"collection-limit.json"
        if ctl.exists() and i>=json.loads(ctl.read_bytes())["limit"]:break
        out=folder/(r["name"]+".json")
        if not out.exists():write(out,one(r,i))
        if (i+1)%10==0 or not i:print("training geometry",i+1,flush=True)
if __name__=="__main__":main()
