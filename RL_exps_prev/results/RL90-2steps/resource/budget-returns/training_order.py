"""Plan a mixed panel from publicly observable initial margins; never read a terminal record."""
from collections import Counter,defaultdict,deque
from banks import HERE,rows,write
import hashlib

def sensor(row):
    g=row["grid"];w=len(g[0]);h=len(g)
    start=next((x,y) for y,line in enumerate(g) for x,c in enumerate(line) if c=="A")
    queue=deque([(start[0],start[1],0)]);seen={start};dist={}
    while queue and len(dist)<2:
        x,y,d=queue.popleft();symbol=g[y][x]
        if symbol in "FR":dist.setdefault(symbol,d)
        for dx,dy in ((0,-1),(1,0),(0,1),(-1,0),(1,-1),(1,1),(-1,1),(-1,-1)):
            xx,yy=x+dx,y+dy
            if (xx,yy) in seen or g[yy][xx]=="#":continue
            if dx and dy and (g[y][xx]=="#" or g[yy][x]=="#"):continue
            seen.add((xx,yy));queue.append((xx,yy,d+1))
    return dist["F"],dist["R"]

def main():
    raw=sorted(rows("fit"),key=lambda r:hashlib.sha256(("budget-returns-fit-v1:"+r["geometry"]).encode()).digest())
    groups=defaultdict(lambda:defaultdict(deque));facts={}
    for r in raw:
        f,h=r["fuel"],r["health"];df,dr=sensor(r)
        tag="tight-fuel" if f-df<=5 else "repair-or-ambiguous" if 2*h-1-dr<=7 or abs(2*h-f-26)<=9 else "ordinary"
        facts[r["name"]]=[tag,df,dr]
    pilot=48;order=[r["name"] for r in raw[:pilot]]
    for r in raw[pilot:]:
        groups[facts[r["name"]][0]][r["tier"]].append(r["name"])
    tiers=("H1","H2","H3","H4");tags=("tight-fuel","repair-or-ambiguous","ordinary")
    it=0
    while len(order)<len(raw):
        for j,k in enumerate(tags):
            for offset in range(4):
                t=tiers[(it+j+offset)%4]
                if groups[k][t]:
                    order.append(groups[k][t].popleft());break
        it+=1
    assert len(order)==len(set(order))==len(raw)
    write(HERE/"training-order.json",dict(pilot=pilot,ids=order,initial_readings=facts,
        stratum_counts=Counter(k[0] for k in facts.values()),purpose="A fixed random prefix then equal allocations to small public fuel margin, repair or ambiguous 2h-f, and remaining cases. No outcomes enter this ordering."))
    print(Counter(k[0] for k in facts.values()),flush=True)
if __name__=="__main__":main()
