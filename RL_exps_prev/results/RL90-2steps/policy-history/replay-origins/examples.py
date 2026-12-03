"""Public paired hidden worlds with an identical complete recorded observation history."""
from common import HERE,PAIRS,MOVES,Environment,Level,Status,w9,step,snapshot,write,read,sha
from collections import Counter

def level(grid,f,h):
    return Level.parse("\n".join(["published counterexample",f"{f} {h}",*grid]))

def drive(grid,stocks,acts):
    e=Environment(level(grid,*stocks));pair=(None,None);views=[];gauges=[];commands=[];services=[]
    for a in acts:
        assert e.status is Status.RUNNING
        v=e.view;views.append(snapshot(v));gauges.append(pair);commands.append(w9(v,pair))
        pair=step(e,a);x,y=e.position;services.append(e.level.grid[y][x])
    views.append(snapshot(e.view));gauges.append(pair)
    return views,gauges,commands,services

def stocks(services,expected,kind):
    choices=[]
    for initial in range(1,100):
        reserve=initial
        for j,c in enumerate(services):
            reserve=100 if c==kind else reserve-(1 if kind=="F" else (j+1)%2==0)
            if reserve<=0:break
        if reserve==expected:choices.append(initial)
    return choices

def main():
    path=PAIRS;results=[]
    for z in read(path)["examples"]:
        actual,other=z["actual"],z["alternative"];acts=list(bytes.fromhex(z["prefix"]));assert len(acts)==z["step"]
        e=Environment(level(actual,99,99));services=[]
        for a in acts:
            step(e,a);x,y=e.position;services.append(e.level.grid[y][x])
        f=stocks(services,z["fuel"],"F");h=stocks(services,z["health"],"R");assert f and h
        count=Counter();best=(-1,None,None);exact=[]
        for f0 in f:
            for h0 in h:
                env=Environment(level(actual,f0,h0));old=(None,None);length=0
                for k in acts:
                    if w9(env.view,old)!=k:break
                    old=step(env,k);length+=1
                count[length]+=1
                if length>best[0]:best=(length,f0,h0)
                if length==len(acts):exact.append([f0,h0])
        s=best[1:];left=drive(actual,s,acts);right=drive(other,s,acts);assert left[:3]==right[:3]
        assert left[0][-1][2]==tuple(z["position"]) and left[0][-1][0]==tuple(z["memory"])
        assert list(left[1][-1])==z["previous"] and list(left[0][-1][5:9])==[*z["current"],z["fuel"],z["health"]]
        results.append(dict(index=z["index"],length=z["step"],best_W9_prefix=best[0],representative=s,
            possible_F0=f,possible_H0=h,exact_W9_stocks=exact,prefix_match_histogram=count,forced=acts,
            computed_prefix_observations=left[0],previous=left[1],recomputed_w9_actions=left[2],
            known_identical_count=len(left[0]),winning_first_moves=z["physically_viable"],
            joint_even_allowing_collisions=z["joint_even_without_limit"],current_scope="outside six-step before-service bound"))
    write(HERE/"opposite-worlds.json",dict(source=sha(path),cases=results))
    print([(r["index"],r["best_W9_prefix"],r["length"],len(r["exact_W9_stocks"])) for r in results],flush=True)
if __name__=="__main__":main()
