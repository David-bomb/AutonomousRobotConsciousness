"""Independent parser and local-view/sensor/stock reconstruction for every selected real command."""
import json
from collections import Counter,deque
from common_run import *
DIR=((0,-1),(1,0),(0,1),(-1,0),(1,-1),(1,1),(-1,1),(-1,-1))
def graph(board,w):
    h=len(board)//w;to={}
    for p,ch in enumerate(board):
        if ch=='#':continue
        x,y=p%w,p//w;ll=[]
        for dx,dy in DIR:
            nx,ny=x+dx,y+dy;q=ny*w+nx
            ok=0<=nx<w and 0<=ny<h and board[q]!='#' and (not dx or not dy or (board[p+dx]!='#' and board[p+w*dy]!='#'))
            ll.append(q if ok else p)
        to[p]=ll
    def bfs(symbol):
        d={p:0 for p,s in enumerate(board) if s==symbol};q=deque(d)
        while q:
            p=q.popleft()
            for z in to[p]:
                if z not in d:d[z]=d[p]+1;q.append(z)
        return d
    return to,bfs('F'),bfs('R')
def replay(row,arm):
    full=''.join(row['grid']);p=full.index('A');g=full.replace('A','.');goal=g.index('B');w=len(row['grid'][0]);hgt=len(row['grid']);to,df,dr=graph(g,w)
    mem=[c if c in 'FR' else '?' for c in g];status='RUNNING';fuel=row['fuel'];hp=row['health'];aa=bytes.fromhex(arm['actions'])
    last=moved=None;old=[None,None];ref=rep=0;events={o['t']:o for o in arm['edits']}
    for t,a in enumerate(aa):
        assert status=='RUNNING'
        if events and t<=max(events):
            x,y=p%w,p//w;window=[]
            for j in range(y-1,y+2):
                line=''
                for i in range(x-1,x+2):
                    if 0<=i<w and 0<=j<hgt:q=i+j*w;mem[q]=g[q];line+=g[q]
                    else:line+='#'
                window.append(line)
            if t in events:
                snapshot=dict(memory=[''.join(mem[j:j+w]) for j in range(0,len(mem),w)],window=window,position=[x,y],dx=goal%w-x,dy=goal//w-y,
                    fuel_distance=df[p],repair_distance=dr[p],fuel=fuel,health=hp,last_move=last,moved=moved,pair=old)
                e=events[t];assert e['observation']==snapshot and e['action']==a!=e['own']
        old=[df[p],dr[p]];q=to[p][a];moved=q!=p;last=a;p=q;fuel-=1;hp-=int(t%2==1)
        if moved and g[p]=='F':fuel=100;ref+=1
        if moved and g[p]=='R':hp=100;rep+=1
        status='SUCCESS' if p==goal else 'EMPTY' if fuel==0 else 'BROKEN' if hp==0 else 'LIMIT' if t+1>=8*len(g) else 'RUNNING'
    assert arm['state']==[status,[p%w,p//w],fuel,hp,len(aa),ref,rep] and status==arm['status']!='RUNNING'
    return len(aa),len(events)
def main():
    primary=read(P/'primary-results.json');banks=['893355101','893355102']
    if primary['passed']:banks+=['893355111','893355112','893355113','893355114','dev']
    counts=Counter();per={}
    for bank in banks:
        source=DIP/'results/E-0016/data/dev.jsonl' if bank=='dev' else P/'banks'/(bank+'.jsonl')
        rr=[json.loads(l) for l in source.read_bytes().splitlines()];hist=Counter()
        for series in ['physical']+(['single'] if bank in ('893355101','893355102') else []):
            for f in sorted((P/(series+'-'+bank)).glob('*.json')):
                z=read(f);row=rr[z['index']];assert row['geometry']==z['geometry']
                for arm in z['arms'].values():
                    n,t=replay(row,arm);hist.update(trips=1,commands=n,real_public_interventions=t)
        per[bank]=hist;counts.update(hist)
    write(P/'physical-audit.json',dict(counts=counts,banks=per,method='New independent graph and resource simulation; recreate all public snapshots at interventions with two prior true gauges. Cross-check all terminal outcomes and complete command lengths.'))
    print('independent replay',counts,flush=True)
if __name__=='__main__':main()
